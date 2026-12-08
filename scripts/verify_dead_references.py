# -*- coding: utf-8 -*-
"""死引用全量验证工具 v1.0 — 防复发机制（死路径与死引用专项治理 2026-08-17）

三个扫描维度（替代临时脚本 _tmp_scan_dead_references.py / _tmp_scan_code_imports.py）：
  A. 活跃配置死路径 — python_path/class/module 等键值指向不存在的模块/类/文件
     （含 _UNAVAILABLE_ 无实现登记、class/module"模块路径.类名"逐级截短验证、迁移层解析）
  B. 代码内 import 死引用 — src/ 下 from .X / from common.X 指向缺失模块
     （跳过 docstring/注释/TYPE_CHECKING；标注 try/except 内可选与真实代码风险）
  C. 文档路径死引用 — docs/design+tasks 中 src/common/...py 指向不存在的文件
     （识别"死路径治理核查"已登记保留标注）

用法:
    .\.venv\Scripts\python.exe scripts\verify_dead_references.py
      # 全量验证，退出码: 0=无死引用 1=存在死引用 2=执行错误
    .\.venv\Scripts\python.exe scripts\verify_dead_references.py --quick
      # 跳过代码 import 扫描（B），仅配置+文档（用于日常快速门禁）
报告: data/training_cache/dead_reference_verify_report.json
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace", line_buffering=True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

REPORT = os.path.join(ROOT, "data", "training_cache",
                      "dead_reference_verify_report.json")

# ───────────────────────────────────────────
# A. 活跃配置死路径
# ───────────────────────────────────────────

EXCLUDE_DIRS = {"_archive", "_generated", "wiring", "system_migration"}
EXCLUDE_FILES = {"name_migration_map.json", "second_recovery.json",
                 "second_verified.json", "connection_graph.json",
                 "file_migration.yaml", "model_alias.yaml"}


import logging
_logger = logging.getLogger(__name__)
def _resolve_active_config(rel_path: str) -> str:
    """P327: 活跃配置路径优先走配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    name = os.path.splitext(os.path.basename(rel_path))[0]
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed:
            return routed
    except Exception as e:
        _logger.debug("_resolve_active_config 操作失败: %s", e)
    return os.path.join(ROOT, rel_path)


ACTIVE_CONFIGS = [
    "configs/common/registries/dynamic_imports.yaml",
    "configs/systems/integration/module_integration.yaml",
    "configs/model/cognitive/cognitive_matrix_assembly.yaml",
    "configs/common/registries/component_registry.yaml",
    "configs/tiandao_system.json",
    "configs/services/training/unified_training.yaml",
    "configs/services/training/train_topology.yaml",
    "configs/services/training/brain_trainable_components.yaml",
    "configs/model/cognitive/consciousness_decision.yaml",
    "configs/common/registries/alias_registry.yaml",
    "configs/common/registries/degradation_points.yaml",
    "configs/common/registries/concept_registry.yaml",
    "configs/common/registries/dependency_registry.yaml",
    "configs/model/sensory/perception_subscriptions.yaml",
    "configs/model/parameter_pass.yaml",
    "configs/model/layers/layers.yaml",
    "configs/model/layers/layer5_engines/engines_cognitive.yaml",
    "configs/model/layers/layer5_engines/engines_perception.yaml",
    "configs/model/layers/layer5_engines/engines_agents.yaml",
    "configs/model/layers/layer5_engines/engines_data.yaml",
    "configs/model/layers/layer5_engines/engines_safety.yaml",
    "configs/model/layers/layer5_engines/engines_tools.yaml",
    "configs/model/layers/layer5_engines/layer5_engines.yaml",
    "configs/model/layers/layer6_runtime/layer6_runtime.yaml",
    "configs/model/layers/layer6_runtime/_system_mount.yaml",
]
EXTRA_DIRS = [
    "configs/modules",
    "configs/module_registry/common",
    "configs/module_registry/systems",
    "configs/module_registry/tiandao",
    "configs/module_registry/wiring",
]

_PATH_KEYS = ("python_path", "class_path", "module_path", "primary_file",
              "target_file", "class", "module")
_IMPORT_RE = re.compile(r"^(common|systems|tiandao)\.[A-Za-z0-9_.]+$")
_CLASS_KEYS = ("class_name", "className")


def _parse(path):
    try:
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        import yaml
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except Exception:
        return None


def _walk(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def _collect_active_refs():
    import importlib as _il
    refs = []
    files = [_resolve_active_config(c) for c in ACTIVE_CONFIGS]
    for d in EXTRA_DIRS:
        base = os.path.join(ROOT, d)
        if os.path.isdir(base):
            for root, dirs, fs in os.walk(base):
                dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS]
                for f in fs:
                    if f in EXCLUDE_FILES or not f.endswith((".yaml", ".yml", ".json")):
                        continue
                    files.append(os.path.join(root, f))

    def resolve_migration(path, cls=""):
        candidates = []
        try:
            from common.L1_0_definitions.system_migration import MigrationResolver
            r = MigrationResolver()
            new_path, status, note = r.resolve_path(path)
            if new_path:
                candidates.append((new_path, status, note))
            if cls:
                nm, nc, cs, cn = r.resolve_class(path, cls)
                if nm and nm != path:
                    candidates.append((nm, cs, cn))
        except Exception as e:
            candidates.append(("", "error", str(e)[:80]))
        return candidates

    for path in files:
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        data = _parse(path)
        if not isinstance(data, dict):
            continue
        for key, value in _walk(data):
            if not isinstance(value, str):
                continue
            if key in _CLASS_KEYS:
                continue  # 类名符号校验已在路径键覆盖
            if key in _PATH_KEYS and value.startswith("src/"):
                ok = os.path.isfile(os.path.join(ROOT, value))
                if not ok:
                    refs.append({"category": "CONFIG_FILE", "src": rel,
                                 "key": key, "path": value, "status": "MISSING",
                                 "msg": "文件不存在"})
                continue
            if key not in _PATH_KEYS or not _IMPORT_RE.match(value):
                continue
            if value.startswith("_UNAVAILABLE_"):
                continue  # 已登记无实现（预期 L8 降级）
            # class/module 键支持"模块路径.类名"逐级截短
            segs = value.split(".")
            mod_path, cls_chain = value, ""
            if key in ("class", "module") and len(segs) >= 3:
                for i in range(len(segs), 0, -1):
                    cand = ".".join(segs[:i])
                    try:
                        _il.import_module(cand)
                        mod_path, cls_chain = cand, ".".join(segs[i:])
                        break
                    except Exception:
                        continue
            status, msg = "", ""
            try:
                mod = _il.import_module(mod_path)
                if cls_chain:
                    obj = mod
                    for seg in cls_chain.split("."):
                        obj = getattr(obj, seg, None)
                        if obj is None:
                            break
                    if obj is None:
                        status, msg = "SYMBOL_MISSING", "类不存在: %s" % cls_chain
                    else:
                        status = "OK"
                else:
                    status = "OK"
            except ModuleNotFoundError as e:
                status, msg = "MODULE_MISSING", "ModuleNotFoundError: %s" % e
            except ImportError as e:
                status, msg = "IMPORT_ERROR", "ImportError: %s" % str(e)[:120]
            except Exception as e:
                status, msg = "IMPORT_ERROR", "%s: %s" % (type(e).__name__, str(e)[:120])
            if status != "OK":
                migrated = False
                for cand, st, note in resolve_migration(value):
                    if not cand:
                        continue
                    try:
                        _il.import_module(cand)
                        migrated = True
                        status, msg = "MIGRATED_OK", "迁移 %s→%s" % (value, cand)
                        break
                    except Exception:
                        continue
            if status in ("MODULE_MISSING", "SYMBOL_MISSING"):
                refs.append({"category": "CONFIG", "src": rel, "key": key,
                             "path": value, "status": status, "msg": msg})
    return refs


def _collect_code_fallbacks():
    import importlib as _il
    refs = []
    fp = os.path.join(SRC, "common", "L4_0_engines", "infra", "unified",
                      "perception", "loop", "modules.py")
    if os.path.isfile(fp):
        text = open(fp, "r", encoding="utf-8").read()
        for m in re.finditer(r'"(\w+)":\s*\("([^"]+)",\s*"([^"]+)"\)', text):
            mod_path, cls_name = m.group(2), m.group(3)
            if mod_path.startswith("_unavailable_"):
                continue
            try:
                mod = _il.import_module(mod_path)
                if not hasattr(mod, cls_name):
                    refs.append({"category": "CODE_FALLBACK", "key": m.group(1),
                                 "path": mod_path, "status": "SYMBOL_MISSING",
                                 "msg": "类不存在: %s" % cls_name})
            except Exception as e:
                refs.append({"category": "CODE_FALLBACK", "key": m.group(1),
                             "path": mod_path, "status": "IMPORT_ERROR",
                             "msg": str(e)[:120]})
    return refs


# ───────────────────────────────────────────
# B. 代码内 import 死引用
# ───────────────────────────────────────────

_REL_RE = re.compile(r"^\s*from\s+(\.+)([\w.]*)\s+import\s+")
_ABS_RE = re.compile(r"^\s*from\s+(common|systems|tiandao)\.([\w.]+)\s+import\s+")


def _module_file_exists(mod_path):
    parts = mod_path.split(".")
    if not parts or parts[0] not in ("common", "systems", "tiandao"):
        return True
    base = os.path.join(SRC, *parts)
    if os.path.isfile(base + ".py"):
        return True
    if os.path.isdir(base) and os.path.isfile(os.path.join(base, "__init__.py")):
        return True
    return False


def _scan_code_imports():
    """返回真实代码内 import 死引用（跳过 docstring/注释/TYPE_CHECKING，标注 try 内）"""
    dead = []

    def indent_of(line):
        return len(line) - len(line.lstrip(" "))

    def code_lines(lines):
        res = []
        in_triple = None
        in_type_checking = 0  # 嵌套 TYPE_CHECKING 块深度
        pending_tc = None
        for i, raw in enumerate(lines):
            line = raw.rstrip("\n")
            # 三引号 docstring 状态
            if in_triple:
                if line.count(in_triple) >= 2:
                    in_triple = None
                elif in_triple in line:
                    in_triple = None
                continue
            if '"""' in line or "'''" in line:
                marker = '"""' if '"""' in line else "'''"
                if line.count(marker) >= 2:
                    continue  # 单行 docstring
                in_triple = marker
                continue
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            # TYPE_CHECKING 块
            if re.match(r"^if\s+TYPE_CHECKING\s*:", stripped):
                pending_tc = indent_of(line)
                continue
            if pending_tc is not None and indent_of(line) > pending_tc:
                continue  # TYPE_CHECKING 块内
            if pending_tc is not None and indent_of(line) <= pending_tc and stripped:
                pending_tc = None
            res.append((i, line))
        return res

    def in_try_block(codelines, idx):
        pure = codelines
        imp_indent = indent_of(pure[idx][1])
        for j in range(idx - 1, -1, -1):
            lj = pure[j][1]
            if re.search(r"\btry\s*:", lj):
                t_indent = indent_of(lj)
                if t_indent < imp_indent:
                    # [修正 2026-08-17] 去掉 40 行向后窗口：try 块超过 40 行
                    # （如 model_registry._register_models_fallback 44 行）时
                    # except 落在窗口外 → 误判"不在 try 内"→ 把 L8 保护误报为
                    # 懒加载 warning。改为扫描到同缩进 def/class 或文件尾为止。
                    for k in range(idx + 1, len(pure)):
                        lk = pure[k][1]
                        if re.match(r"^\s*except\b", lk) and indent_of(lk) == t_indent:
                            return True
                        if re.match(r"^\s*(def |class )", lk) and indent_of(lk) <= t_indent:
                            break
                    break
        return False

    for root, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "_archive", "_generated")]
        for f in files:
            if not f.endswith(".py"):
                continue
            fp = os.path.join(root, f)
            rel = os.path.relpath(fp, ROOT).replace("\\", "/")
            rel_src = os.path.relpath(fp, SRC).replace("\\", "/")
            rel_dir = os.path.dirname(rel_src)
            if rel_dir in ("", "."):
                continue
            pkg_dir = rel_dir.replace("/", ".")
            lines = open(fp, "r", encoding="utf-8", errors="replace").readlines()
            codelines = code_lines(lines)
            for idx, (ln, line) in enumerate(codelines):
                stripped = line.strip()
                m = _REL_RE.match(stripped)
                if m:
                    dots, rest = m.group(1), m.group(2)
                    if rest:
                        depth = len(dots) - 1
                        pkg = pkg_dir.split(".")
                        if depth > 0:
                            pkg = pkg[:-depth]
                        mod = ".".join(pkg + rest.split("."))
                    else:
                        mod = pkg_dir
                    if not _module_file_exists(mod):
                        dead.append({"file": rel, "kind": "REL", "module": mod,
                                     "optional": in_try_block(codelines, idx)})
                    continue
                m = _ABS_RE.match(stripped)
                if m:
                    mod = m.group(1) + "." + m.group(2)
                    if not _module_file_exists(mod):
                        dead.append({"file": rel, "kind": "ABS", "module": mod,
                                     "optional": in_try_block(codelines, idx)})
    return dead


# ───────────────────────────────────────────
# C. 文档路径死引用
# ───────────────────────────────────────────

def _collect_doc_refs():
    refs = []
    for d in ("docs/design", "docs/tasks"):
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            for f in files:
                if not f.endswith(".md"):
                    continue
                p = os.path.join(root, f)
                rel = os.path.relpath(p, ROOT).replace("\\", "/")
                try:
                    text = open(p, "r", encoding="utf-8", errors="replace").read()
                except Exception:
                    continue
                dep_bases, annotations = set(), []
                for cm in re.finditer(
                        r"<!--\s*(?:历史路径|教学示例)[^>]*死路径治理核查[^>]*-->", text):
                    dep_bases.update(re.findall(r"([A-Za-z0-9_]+\.py)", cm.group(0)))
                    annotations.append(cm.group(0))
                for m in re.finditer(r"src/common/[A-Za-z0-9_./-]+\.py", text):
                    tail = text[m.end():m.end() + 120]
                    base_name = m.group(0).split("/")[-1]
                    path_head = m.group(0).rsplit("/", 1)[0]
                    registered = ("死路径治理核查" in tail or
                                  base_name in dep_bases or
                                  any(path_head in a for a in annotations))
                    if not os.path.isfile(os.path.join(ROOT, m.group(0))) and not registered:
                        refs.append({"doc": rel, "path": m.group(0)})
    return refs


# ───────────────────────────────────────────
# 主入口
# ───────────────────────────────────────────

def _src_module_import_ok(rel_file: str) -> tuple[bool, str]:
    """尝试 import 源模块（src/xxx.py → 模块路径），判断其是否加载即炸。
    返回 (是否可导入, 错误摘要)。import 成功 → 该 import 为函数内懒加载（非加载即炸）。"""
    if not rel_file.startswith("src/"):
        return True, ""
    mod = rel_file[4:-3].replace("/", ".")
    import importlib
    try:
        importlib.import_module(mod)
        return True, ""
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, str(e)[:80])


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    issues = []

    # A. 配置
    config_dead = _collect_active_refs()
    fb_dead = _collect_code_fallbacks()
    issues.extend({"category": "CONFIG", **r} for r in config_dead)
    issues.extend({"category": "CODE_FALLBACK", **r} for r in fb_dead)

    # B. 代码 import（分层：critical 加载即炸 / warning 函数内懒加载 / info try 内可选）
    code_dead = [] if quick else _scan_code_imports()
    code_critical, code_warning, code_info = [], [], []
    for r in code_dead:
        if r["optional"]:
            code_info.append(r)
            continue
        ok, err = _src_module_import_ok(r["file"])
        if ok:
            code_warning.append(r)
        else:
            r["msg"] = "加载即炸: %s" % err
            code_critical.append(r)
    for r in code_critical:
        issues.append({"category": "CODE_IMPORT", "status": "CRITICAL",
                       "path": r["module"], "src": r["file"],
                       "msg": r["msg"], "kind": r["kind"]})

    # C. 文档
    doc_dead = _collect_doc_refs()
    issues.extend({"category": "DOC", "path": r["path"], "src": r["doc"],
                   "status": "MISSING", "msg": "文档路径不存在"} for r in doc_dead)

    print("=" * 64)
    print("  死引用全量验证 (verify_dead_references.py v1.0)")
    print("=" * 64)
    print("  配置死路径        : %d" % len(config_dead))
    print("  代码 fallback     : %d" % len(fb_dead))
    if not quick:
        print("  代码内 import     : %d (critical %d / 懒加载 %d / try内可选 %d)" % (
            len(code_dead), len(code_critical), len(code_warning), len(code_info)))
    print("  文档死引用        : %d" % len(doc_dead))

    if code_warning:
        print("\n--- 函数内懒加载死引用（运行时触发才风险，建议逐步修正）---")
        for r in sorted(code_warning, key=lambda x: x["module"]):
            print("  [%s] %-58s <- %s" % (r["kind"], r["module"], r["file"]))

    if issues:
        print("\n--- 需要修复的死引用（critical）---")
        for r in sorted(issues, key=lambda x: (x["category"], x["path"])):
            print("  [%s] %s  <- %s | %s" % (
                r["category"], r["path"], r.get("src", ""), r.get("msg", "")[:70]))

    report = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "quick": quick,
        "config_dead": len(config_dead),
        "code_fallback_dead": len(fb_dead),
        "code_import_dead": len(code_dead),
        "code_import_critical": len(code_critical),
        "code_import_lazy": len(code_warning),
        "code_import_optional": len(code_info),
        "doc_dead": len(doc_dead),
        "total": len(issues),
        "issues": issues,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("-" * 64)
    if issues:
        print("  结果: ❌ 发现 %d 条需修复死引用 → 报告 %s (%.1fs)" % (
            len(issues), REPORT, report["elapsed_s"]))
        sys.exit(1)
    print("  结果: ✅ 无需修复死引用（%d 条懒加载建议逐步修正，%.1fs）" % (
        len(code_warning), report["elapsed_s"]))
    sys.exit(0)


if __name__ == "__main__":
    main()
