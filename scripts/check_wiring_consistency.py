#!/usr/bin/env python
"""CI 检查: wiring 配置节点 → module_registry / wiring_concept_registry 一致性

验证两层一致性:
  1. wiring_concept_registry.yaml 中每个 concept 的 maps_to 必须在 module_registry 注册
  2. configs/model/wiring/*.yaml 中所有 source/target 引用必须满足以下之一:
     - 在 module_registry 中已注册为 module_id
     - 在 wiring_concept_registry.yaml 中已定义为 concept
     - 属于动态/占位符(以 ${ env. config. wiring. 开头)

用法:
  python scripts/check_wiring_consistency.py [--ci] [--max-unresolved N]

退出码:
  0: 通过(未解析引用数 <= 阈值)
  1: 失败(未解析引用数 > 阈值)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
WIRING_DIR = CONFIGS / "model" / "wiring"
MODULE_REGISTRY = CONFIGS / "model" / "module_registry"
# P327: 优先走配置路由（配置文件已迁移到 configs/model/wiring/）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
CONCEPT_REGISTRY = CONFIGS / "model" / "wiring" / "wiring_concept_registry.yaml"
try:
    sys.path.insert(0, str(ROOT / "src"))
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed_concept = _get_cfg("wiring_concept_registry", required=False)
    if _routed_concept:
        CONCEPT_REGISTRY = Path(_routed_concept)
    _routed_index = _get_cfg("wiring_index", required=False)
    if _routed_index:
        WIRING_DIR = Path(_routed_index).parent
except Exception as e:
    _logger.debug("模块操作失败: %s", e)

# 占位符前缀(动态/环境变量,不需要静态注册)
PLACEHOLDER_PREFIXES = ("${", "env.", "config.", "wiring.", "shell.")


import logging
_logger = logging.getLogger(__name__)
def is_placeholder(value: str) -> bool:
    """判断是否为动态占位符(无需静态注册)"""
    if not isinstance(value, str):
        return False
    return value.startswith(PLACEHOLDER_PREFIXES) or value == ""


def _is_method_or_metric(value: str) -> bool:
    """判断是否为方法调用或统计指标(非节点引用)

    过滤规则:
      - 包含 () 的方法调用(如 engine.analyze())
      - 以 .stats / .metrics / .avg_latency 等结尾的统计指标
      - 以 _ 开头的私有方法/属性(如 _init_log)
      - 包含 / 的工作流标签(如 explore/deepen/verify)
    """
    if not isinstance(value, str):
        return False
    if "()" in value:
        return True
    if value.endswith((".stats", ".metrics", ".avg_latency", ".avg_throughput", ".total_count")):
        return True
    # 形如 bridge._init_log 的私有方法引用
    if "._" in value:
        return True
    if "/" in value:
        return True
    return False


def load_module_ids(reg_path: Path) -> tuple[set[str], set[str]]:
    """加载 module_registry（切片目录优先，单文件回退，Phase 10-补丁17）
    返回: (module_id 集合, python_path 集合) — 均排除废弃模块
    """
    modules: list = []
    if reg_path.is_dir():
        for f in sorted(reg_path.rglob("[0-9]*.yaml")):
            with open(f, "r", encoding="utf-8") as fh:
                reg = yaml.safe_load(fh) or {}
            modules.extend(reg.get("modules", []) or [])
    elif reg_path.exists():
        with open(reg_path, "r", encoding="utf-8") as f:
            reg = yaml.safe_load(f) or {}
        modules = reg.get("modules", []) or []
    ids: set[str] = set()
    paths: set[str] = set()
    for mod in modules:
        if mod.get("deprecated"):
            continue
        mid = mod.get("module_id")
        if mid:
            ids.add(mid)
        py_path = mod.get("python_path")
        if py_path:
            paths.add(py_path)
        # 别名也视为已注册
        for alias in mod.get("aliases", []) or []:
            ids.add(alias)
    return ids, paths


def load_concepts(concept_path: Path) -> tuple[set[str], dict[str, list[str]]]:
    """加载 wiring_concept_registry.yaml
    返回: (concept_name 集合, concept -> maps_to 映射)
    """
    if not concept_path.exists():
        return set(), {}
    with open(concept_path, "r", encoding="utf-8") as f:
        reg = yaml.safe_load(f) or {}
    names: set[str] = set()
    mapping: dict[str, list[str]] = {}
    for c in reg.get("concepts", []):
        name = c.get("concept")
        if name:
            names.add(name)
            mapping[name] = c.get("maps_to", []) or []
        for alias in c.get("aliases", []) or []:
            names.add(alias)
    return names, mapping


def collect_wiring_refs(wiring_dir: Path) -> set[str]:
    """扫描 configs/model/wiring/*.yaml 中所有 source/target 引用"""
    refs: set[str] = set()
    if not wiring_dir.exists():
        return refs
    for yfile in wiring_dir.glob("*.yaml"):
        try:
            with open(yfile, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except Exception:
            continue
        if data is None:
            continue
        _extract_refs(data, refs)
    return refs


def _extract_refs(obj, refs: set[str]) -> None:
    """递归提取 source/target 字段值"""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in ("source", "target"):
                if isinstance(val, str):
                    refs.add(val)
                elif isinstance(val, list):
                    for v in val:
                        if isinstance(v, str):
                            refs.add(v)
            else:
                _extract_refs(val, refs)
    elif isinstance(obj, list):
        for item in obj:
            _extract_refs(item, refs)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="检查 wiring → module_registry 一致性"
    )
    parser.add_argument("--ci", action="store_true", help="CI 模式(失败时 exit 1)")
    parser.add_argument(
        "--max-unresolved",
        type=int,
        default=0,
        help="允许的最大未解析引用数",
    )
    parser.add_argument(
        "--registry",
        default="configs/model/module_registry",
    )
    parser.add_argument(
        "--concepts",
        default=str(CONCEPT_REGISTRY),
    )
    args = parser.parse_args()

    module_ids, python_paths = load_module_ids(ROOT / args.registry)
    concept_names, concept_maps = load_concepts(ROOT / args.concepts)
    wiring_refs = collect_wiring_refs(WIRING_DIR)

    # ── 检查1: concept 的 maps_to 必须在 module_registry 注册 ──
    # maps_to 使用 python_path 格式,因此同时匹配 module_id 和 python_path
    unresolved_maps: list[tuple[str, str]] = []
    for concept, maps_to in concept_maps.items():
        for target in maps_to:
            if is_placeholder(target):
                continue
            if target in module_ids or target in python_paths:
                continue
            unresolved_maps.append((concept, target))

    # ── 检查2: wiring 中的 source/target 必须已注册 ──
    unresolved_refs: list[str] = []
    for ref in sorted(wiring_refs):
        if is_placeholder(ref):
            continue
        # 过滤方法调用/统计指标(非节点引用)
        if _is_method_or_metric(ref):
            continue
        if ref in module_ids or ref in python_paths:
            continue
        if ref in concept_names:
            continue
        unresolved_refs.append(ref)

    print("📊 wiring → module_registry 一致性检查:")
    print(f"   module_registry 已注册模块: {len(module_ids)}")
    print(f"   wiring_concept_registry 概念: {len(concept_names)}")
    print(f"   wiring 配置中 source/target 引用: {len(wiring_refs)}")
    print(f"   concept maps_to 未解析 (建议): {len(unresolved_maps)}")
    print(f"   wiring source/target 未解析 (硬门禁): {len(unresolved_refs)}")

    if unresolved_maps:
        print(f"\n⚠️  concept maps_to 未解析 (建议,前10个):")
        for concept, target in unresolved_maps[:10]:
            print(f"   - {concept} -> {target}")
        if len(unresolved_maps) > 10:
            print(f"   ... 还有 {len(unresolved_maps) - 10} 个")

    if unresolved_refs:
        print(f"\n⚠️  wiring source/target 未解析 (前20个):")
        for ref in unresolved_refs[:20]:
            print(f"   - {ref}")
        if len(unresolved_refs) > 20:
            print(f"   ... 还有 {len(unresolved_refs) - 20} 个")

    # maps_to 未解析视为建议(部分映射指向前瞻性模块,尚未实现)
    # wiring source/target 未解析视为硬门禁(必须注册)
    if args.ci and len(unresolved_refs) > args.max_unresolved:
        print(
            f"\n❌ CI 失败: wiring source/target 未解析 {len(unresolved_refs)} > 阈值 {args.max_unresolved}"
        )
        return 1

    print(
        f"\n✅ 通过: wiring source/target 未解析 {len(unresolved_refs)} <= 阈值 {args.max_unresolved}"
    )
    if unresolved_maps:
        print(
            f"   (另有 {len(unresolved_maps)} 个 concept maps_to 指向前瞻性模块,仅作建议)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
