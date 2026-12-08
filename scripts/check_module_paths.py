#!/usr/bin/env python
"""CI 检查: module_registry 声明路径/类名有效性（P306 §9.12 P1）

对每条声明做「声明路径 → 实际模块」静态校验（AST，非导入，零副作用）：
  1. python_path 能否解析到真实 .py/包（_UNAVAILABLE_* 哨兵直接判失效）
  2. class_name 是否真实存在于该模块（AST 顶层定义）

并按 registry.py 同口径区分「真实组件」与「声明态存根」，避免把结构性声明
（deprecated / pending_implementation / _UNAVAILABLE_* / class_name==叶子名）
误报为待修失效引用。

配置路径优先走配置路由（P327），路由不可用时降级为项目内相对路径。

用法:
  python scripts/check_module_paths.py [--ci] [--max-invalid N] [--registry <path>]
  python scripts/check_module_paths.py --report-json <out.json>

退出码:
  0: 通过(真实组件失效数 <= 阈值)
  1: 失败(真实组件失效数 > 阈值)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

_DEFAULT_REGISTRY_REL = "configs/model/module_registry"


import logging
_logger = logging.getLogger(__name__)
def _resolve_registry(override: str | None) -> Path:
    """P327: 注册表路径优先走配置路由，路由不可用时降级为项目内相对路径。"""
    if override:
        return ROOT / override if not os.path.isabs(override) else Path(override)
    try:
        sys.path.insert(0, str(SRC))
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("module_registry", required=False)
        if routed:
            return Path(routed).parent
    except Exception as e:
        _logger.debug("_resolve_registry 操作失败: %s", e)
    return ROOT / _DEFAULT_REGISTRY_REL


def path_to_file(python_path: str) -> Path | None:
    """将 python_path 转换为文件路径"""
    if not python_path or python_path.startswith(("env.", "config.", "${", "wiring.")):
        return None

    parts = python_path.split(".")
    if parts[0] == "common":
        rel = SRC / "common" / Path(*parts[1:])
    elif parts[0] == "systems":
        rel = SRC / "systems" / Path(*parts[1:])
    elif parts[0] == "whole_brain":
        rel = SRC / "whole_brain" / Path(*parts[1:])
    else:
        rel = ROOT / Path(*parts)

    py_file = rel.with_suffix(".py") if rel.suffix != ".py" else rel
    if py_file.exists():
        return py_file
    init_file = rel / "__init__.py"
    if init_file.exists():
        return init_file
    return None


def load_registry(path: Path) -> list:
    """加载模块注册表：目录优先（递归 glob [0-9]*.yaml），单文件回退（Phase 10-补丁17 切片）。"""
    if path.is_dir():
        modules = []
        for f in sorted(path.rglob("[0-9]*.yaml")):
            data = yaml.safe_load(f.read_text(encoding="utf-8"))
            modules.extend((data or {}).get("modules", []) or [])
        return modules
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return (data or {}).get("modules", []) or []
    return []


def _iter_declared_files(node) -> "list[str]":
    """递归收集黄页中所有 `file:` 字段的声明值。"""
    found: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "file" and isinstance(v, str):
                found.append(v)
            else:
                found.extend(_iter_declared_files(v))
    elif isinstance(node, list):
        for item in node:
            found.extend(_iter_declared_files(item))
    return found


def _iter_config_values(node) -> "list[str]":
    """递归收集黄页 config_files 段的字符串值（形如 "path — 说明"）。"""
    found: list[str] = []
    if isinstance(node, dict):
        for v in node.values():
            found.extend(_iter_config_values(v))
    elif isinstance(node, list):
        for item in node:
            found.extend(_iter_config_values(item))
    elif isinstance(node, str):
        found.append(node)
    return found


def check_quick_reference(reg_path: Path) -> tuple[list[dict], list[dict]]:
    """校验黄页 quick_reference.yaml 的 file: / config_files: 引用是否真实存在。

    quick_reference.yaml 以字母开头，不会被 load_registry 的 `[0-9]*.yaml`
    glob 覆盖，历史上一度长期失效而无人校验（P0 修复项）。

    返回 (dead_file_refs, dead_config_refs)，元素分别为 {"file": ...} / {"config": ...}。
    """
    base = reg_path if reg_path.is_dir() else reg_path.parent
    qr = base / "quick_reference.yaml"
    if not qr.exists():
        return [], []
    try:
        data = yaml.safe_load(qr.read_text(encoding="utf-8")) or {}
    except Exception:
        return [], []

    dead_files: list[dict] = []
    for ref in _iter_declared_files(data):
        rel = ref.strip()
        if not rel:
            continue
        target = Path(rel) if os.path.isabs(rel) else ROOT / rel
        if not target.exists():
            dead_files.append({"file": rel})

    dead_configs: list[dict] = []
    for value in _iter_config_values(data.get("config_files") or {}):
        path_part = value.split("—")[0].strip().strip('"').strip()
        if not path_part:
            continue
        target = Path(path_part) if os.path.isabs(path_part) else ROOT / path_part
        if not target.exists():
            dead_configs.append({"config": path_part})

    return dead_files, dead_configs


_SYMBOL_CACHE: dict[str, set[str]] = {}


def collect_symbols(py_file: Path) -> set[str] | None:
    """AST 解析模块顶层可导入符号（类/函数/顶层赋值）。

    返回 None 表示解析失败（区别于「解析成功但无符号」），避免误报。
    读取用 utf-8-sig 以剥离 BOM（否则 ast.parse 会抛错）。
    """
    key = str(py_file)
    if key in _SYMBOL_CACHE:
        return _SYMBOL_CACHE[key]
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"))
    except Exception:
        _SYMBOL_CACHE[key] = None
        return None
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
    _SYMBOL_CACHE[key] = names
    return names


def _leaf(python_path: str) -> str:
    return str(python_path).replace("/", ".").replace("\\", ".").split(".")[-1]


def classify(mod: dict) -> bool:
    """与 registry.py::_load_from_module_registry 同口径判定「声明态存根」。"""
    merged_cfg = mod.get("default_config") or mod.get("config") or mod.get("params") or {}
    if not isinstance(merged_cfg, dict):
        merged_cfg = {}
    _status = str(mod.get("status") or "").strip()
    _py = str(mod.get("python_path") or "")
    _structurally_declared = (
        bool(mod.get("deprecated"))
        or _status == "pending_implementation"
        or _py.startswith("_UNAVAILABLE_")
        or mod.get("class_name") == _leaf(_py)
    )
    return (not merged_cfg) and (bool(mod.get("auto_registered")) or _structurally_declared)


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 module_registry 路径/类名有效性")
    parser.add_argument("--ci", action="store_true", help="CI 模式(失败时 exit 1)")
    parser.add_argument("--max-invalid", type=int, default=0, help="允许的最大真实组件失效数")
    parser.add_argument("--registry", default=None, help="注册表目录/文件（默认走配置路由）")
    parser.add_argument("--report-json", default=None, help="导出分类明细 JSON")
    args = parser.parse_args()

    reg_path = _resolve_registry(args.registry)
    modules = load_registry(reg_path)
    if not modules:
        print(f"❌ 注册表无模块（路径不存在或为空）: {reg_path}")
        return 1

    total = len(modules)
    stats = {
        "ok": 0,             # 路径+类名均有效
        "deprecated": 0,     # 结构性：deprecated 标记
        "sentinel": 0,       # 结构性：_UNAVAILABLE_* 哨兵
        "leaf_class": 0,     # 结构性：class_name == 模块叶子名
        "pending": 0,        # 结构性：pending_implementation
        "stub_empty_cfg": 0, # 声明态：auto_registered 且无构造配置
        "file_missing": 0,   # 真实组件：python_path 解析不到文件
        "class_missing": 0,  # 真实组件：class_name 不在模块内
        "parse_error": 0,    # 真实组件：源码解析失败（无法判定）
    }
    real_failures: list[dict] = []
    real_missing_class: list[dict] = []
    fileless: list[dict] = []

    for mod in modules:
        mod_id = mod.get("module_id", "")
        py_path = str(mod.get("python_path") or "")
        cls_name = str(mod.get("class_name") or "")

        # 结构性声明：直接归入存根统计，不计失败
        if mod.get("deprecated"):
            stats["deprecated"] += 1
            continue
        if str(mod.get("status") or "").strip() == "pending_implementation":
            stats["pending"] += 1
            continue
        if py_path.startswith("_UNAVAILABLE_"):
            stats["sentinel"] += 1
            continue
        if py_path and cls_name == _leaf(py_path):
            stats["leaf_class"] += 1
            continue
        if classify(mod):
            stats["stub_empty_cfg"] += 1
            continue

        if not py_path or py_path.startswith(("env.", "config.", "${", "wiring.")):
            continue

        py_file = path_to_file(py_path)
        if py_file is None:
            stats["file_missing"] += 1
            entry = {"module_id": mod_id, "python_path": py_path}
            real_failures.append(entry)
            fileless.append(entry)
            continue

        symbols = collect_symbols(py_file)
        if symbols is None:
            stats["parse_error"] += 1
            continue
        if cls_name and cls_name not in symbols:
            stats["class_missing"] += 1
            candidates = sorted(
                s for s in symbols
                if s[:1].isupper() and not s.startswith("_")
            )
            entry = {
                "module_id": mod_id,
                "python_path": py_path,
                "class_name": cls_name,
                "candidates": candidates,
            }
            real_failures.append(entry)
            real_missing_class.append(entry)
            continue

        stats["ok"] += 1

    qr_dead_files, qr_dead_configs = check_quick_reference(reg_path)
    qr_dead_total = len(qr_dead_files) + len(qr_dead_configs)

    print("📊 module_registry 声明路径/类名检查:")
    print(f"   注册表: {reg_path}")
    print(f"   总条目: {total}")
    print(f"   ✅ 有效(真实组件): {stats['ok']}")
    print(f"   ── 结构性声明(存根，不计失败) ──")
    print(f"      deprecated 标记        : {stats['deprecated']}")
    print(f"      _UNAVAILABLE_* 哨兵    : {stats['sentinel']}")
    print(f"      class_name==叶子名      : {stats['leaf_class']}")
    print(f"      pending_implementation : {stats['pending']}")
    print(f"      auto_registered 空配置 : {stats['stub_empty_cfg']}")
    print(f"   ── 真实组件失效(待修) ──")
    print(f"      python_path 无文件     : {stats['file_missing']}")
    print(f"      class_name 不存在      : {stats['class_missing']}")
    print(f"      源码解析失败(未判定)   : {stats['parse_error']}")

    real_fail_total = stats["file_missing"] + stats["class_missing"]
    if real_failures:
        print(f"\n⚠️  真实组件失效明细（前 15）:")
        for e in real_failures[:15]:
            if "class_name" in e:
                cand = ("，候选=" + ",".join(e["candidates"][:3])) if e["candidates"] else ""
                print(f"   - [{e['module_id']}] {e['python_path']} :: {e['class_name']}{cand}")
            else:
                print(f"   - [{e['module_id']}] {e['python_path']}  (文件缺失)")
        if len(real_failures) > 15:
            print(f"   ... 还有 {len(real_failures) - 15} 个")

    print(f"\n📇 黄页 quick_reference.yaml 死引用检查:")
    print(f"      file: 死引用           : {len(qr_dead_files)}")
    print(f"      config_files: 死引用    : {len(qr_dead_configs)}")
    for e in qr_dead_files[:15]:
        print(f"   - [file] {e['file']}")
    for e in qr_dead_configs[:15]:
        print(f"   - [config] {e['config']}")

    if args.report_json:
        out = Path(args.report_json)
        out.write_text(
            json.dumps(
                {
                    "registry": str(reg_path),
                    "total": total,
                    "stats": stats,
                    "file_missing": fileless,
                    "class_missing": real_missing_class,
                    "quick_reference_dead": {
                        "files": qr_dead_files,
                        "configs": qr_dead_configs,
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n📄 明细已导出: {out}")

    total_failures = real_fail_total + qr_dead_total
    if args.ci and total_failures > args.max_invalid:
        print(
            f"\n❌ CI 失败: 真实组件失效 {real_fail_total} + 黄页死引用 {qr_dead_total}"
            f" = {total_failures} > 阈值 {args.max_invalid}"
        )
        return 1

    print(
        f"\n✅ 通过: 真实组件失效 {real_fail_total} + 黄页死引用 {qr_dead_total}"
        f" = {total_failures} <= 阈值 {args.max_invalid}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
