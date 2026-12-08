# -*- coding: utf-8 -*-
"""
配置文件联动一致性验证工具
=============================================
验证 concept_registry.yaml 与其他配置文件的交叉引用一致性。

检查规则：
  1. canonical 类名是否与其他配置文件一致
  2. cross_refs 中引用的键名是否真实存在
  3. deprecation.yaml 中的 symbol 是否在概念注册表中
  4. module_registry.yaml 中的 class_name 是否匹配
  5. concept_registry 中的变体文件路径是否有效

用途：
  python scripts/config_coherence.py              # 标准检查
  python scripts/config_coherence.py --quick      # 仅检查 cross_refs 键名
  python scripts/config_coherence.py --ci         # CI模式，有问题则exit(1)
  python scripts/config_coherence.py --report     # 输出JSON报告
"""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Set
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"


import logging
_logger = logging.getLogger(__name__)
def _resolve_config(name: str, fallback: Path) -> Path:
    """P327: 路由优先解析配置路径，路由不可用/目标缺失 → 回退旧路径（L8）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg(name, required=False)
        if _routed:
            return Path(_routed)
    except Exception as e:
        _logger.debug("_resolve_config 操作失败: %s", e)
    return fallback


CONFIG_FILES = {
    "concept_registry": CONFIGS_DIR / "concept_registry.yaml",
    "alias_registry": CONFIGS_DIR / "alias_registry.yaml",
    "concept_variants": _resolve_config(
        "concept_variants", CONFIGS_DIR / "concept_variants.yaml"),
    "concept_equivalence": _resolve_config(
        "concept_equivalence", CONFIGS_DIR / "concept_equivalence.yaml"),
    "module_registry": CONFIGS_DIR / "module_registry.yaml",
    "deprecation": CONFIGS_DIR / "lifecycle" / "deprecation.yaml",
}

# ── YAML 加载 ─────────────────────────────────────────

def load_yaml(path: Path) -> Dict[str, Any]:
    """加载 YAML 文件"""
    if not path.exists():
        return {}
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[WARN] 无法加载 {path.name}: {e}", file=sys.stderr)
        return {}


def load_all_configs() -> Dict[str, Dict[str, Any]]:
    """加载所有相关配置文件"""
    return {name: load_yaml(path) for name, path in CONFIG_FILES.items()}


# ── 检查函数 ───────────────────────────────────────────

class CoherenceReport:
    """一致性报告"""
    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.passes: List[str] = []

    def error(self, msg: str):
        self.errors.append(msg)

    def warn(self, msg: str):
        self.warnings.append(msg)

    def ok(self, msg: str):
        self.passes.append(msg)

    def has_errors(self) -> bool:
        return len(self.errors) > 0


def check_cross_refs_keys(configs: Dict[str, Any], report: CoherenceReport):
    """检查 concept_registry.cross_refs 中引用的键名是否真实存在"""
    registry = configs.get("concept_registry", {})
    concepts = registry.get("concepts", {})
    cross_refs = registry.get("cross_refs", {})

    if not cross_refs:
        report.warn("concept_registry.yaml 缺少 cross_refs 段")
        return

    for concept_key, refs in cross_refs.items():
        # 检查 concept_key 是否存在于 concepts 中
        if concept_key not in concepts:
            report.error(f"cross_refs 中的概念 '{concept_key}' 在 concepts 中不存在")

        # 检查 alias_registry 引用
        if "alias_registry" in refs:
            ar_key = refs["alias_registry"]
            ar_dups = configs.get("alias_registry", {}).get("concept_duplicates", {})
            if ar_key not in ar_dups:
                report.error(
                    f"cross_refs.{concept_key}.alias_registry='{ar_key}' "
                    f"在 alias_registry.yaml concept_duplicates 中不存在"
                )
            else:
                report.ok(f"cross_refs.{concept_key} → alias_registry.concept_duplicates.{ar_key} ✓")

        # 检查 concept_variants 引用
        if "concept_variants" in refs:
            cv_key = refs["concept_variants"]
            cv_families = configs.get("concept_variants", {}).get("variant_families", {})
            if cv_key not in cv_families:
                report.warn(
                    f"cross_refs.{concept_key}.concept_variants='{cv_key}' "
                    f"在 concept_variants.yaml variant_families 中不存在"
                )
            else:
                report.ok(f"cross_refs.{concept_key} → concept_variants.variant_families.{cv_key} ✓")

        # 检查 concept_equivalence 引用
        if "concept_equivalence" in refs:
            ce_key = refs["concept_equivalence"]
            ce_equivs = configs.get("concept_equivalence", {}).get("equivalences", {})
            if ce_key not in ce_equivs:
                report.warn(
                    f"cross_refs.{concept_key}.concept_equivalence='{ce_key}' "
                    f"在 concept_equivalence.yaml equivalences 中不存在"
                )
            else:
                report.ok(f"cross_refs.{concept_key} → concept_equivalence.equivalences.{ce_key} ✓")

        # 检查 deprecation 引用
        if "deprecation" in refs:
            deps = configs.get("deprecation", {}).get("deprecations", [])
            dep_symbols = {d.get("symbol", "") for d in deps}
            for sym in refs["deprecation"]:
                if sym not in dep_symbols:
                    report.warn(
                        f"cross_refs.{concept_key}.deprecation 包含 '{sym}' "
                        f"但该 symbol 不在 deprecation.yaml 中"
                    )
                else:
                    report.ok(f"cross_refs.{concept_key} → deprecation.{sym} ✓")


def check_canonical_consistency(configs: Dict[str, Any], report: CoherenceReport):
    """检查 canonical 类名在不同配置文件间的一致性"""
    registry = configs.get("concept_registry", {})
    concepts = registry.get("concepts", {})
    cross_refs = registry.get("cross_refs", {})
    ar_dups = configs.get("alias_registry", {}).get("concept_duplicates", {})

    for concept_key, concept_data in concepts.items():
        canonical = concept_data.get("canonical", {})
        canonical_class = canonical.get("class", "")
        if not canonical_class:
            continue

        # 查找对应的 alias_registry 条目
        refs = cross_refs.get(concept_key, {})
        ar_key = refs.get("alias_registry")
        if ar_key and ar_key in ar_dups:
            ar_entry = ar_dups[ar_key]
            ar_primary = ar_entry.get("primary", "")
            if ar_primary and ar_primary != canonical_class:
                report.warn(
                    f"概念 '{concept_key}' canonical 类名不一致: "
                    f"concept_registry='{canonical_class}' vs "
                    f"alias_registry primary='{ar_primary}'"
                )


def check_deprecation_coverage(configs: Dict[str, Any], report: CoherenceReport):
    """检查 deprecation.yaml 中涉及的类是否在概念注册表中"""
    registry = configs.get("concept_registry", {})
    concepts = registry.get("concepts", {})
    deps = configs.get("deprecation", {}).get("deprecations", [])

    # 收集概念注册表中的所有类名
    all_registered_classes: Set[str] = set()
    for concept_key, concept_data in concepts.items():
        canonical = concept_data.get("canonical", {})
        if canonical.get("class"):
            all_registered_classes.add(canonical["class"])
        for variant in concept_data.get("variants", []):
            if variant.get("class"):
                all_registered_classes.add(variant["class"])
        for alias in concept_data.get("aliases", []):
            all_registered_classes.add(alias)

    for dep in deps:
        symbol = dep.get("symbol", "")
        # 移除括号内容（如 BaseWorldModel(engines) -> BaseWorldModel）
        base_symbol = symbol.split("(")[0].strip() if "(" in symbol else symbol
        if base_symbol not in all_registered_classes:
            report.warn(
                f"deprecation.yaml 中的 '{symbol}' 未在 concept_registry.yaml 中注册"
            )
        else:
            report.ok(f"deprecation.{symbol} → concept_registry ✓")


def check_module_registry_refs(configs: Dict[str, Any], report: CoherenceReport):
    """检查 module_registry.yaml 中的引用是否有效"""
    mods = configs.get("module_registry", {}).get("modules", [])
    if not mods:
        report.warn("module_registry.yaml 为空或加载失败")
        return

    # 统计引用已删除路径的模块
    registry = configs.get("concept_registry", {})
    concepts = registry.get("concepts", {})
    valid_paths: Set[str] = set()
    for concept_data in concepts.values():
        canonical = concept_data.get("canonical", {})
        if canonical.get("file"):
            valid_paths.add(canonical["file"].replace("/", "."))
        for variant in concept_data.get("variants", []):
            if variant.get("file"):
                valid_paths.add(variant["file"].replace("/", "."))

    # 检查 module_registry 中的 python_path
    archive_refs = 0
    for mod in mods:
        py_path = mod.get("python_path", "")
        if "archive" in py_path.lower():
            archive_refs += 1
            report.error(f"module_registry 中存在 archive 引用: {mod.get('module_id', '?')} → {py_path}")

    if archive_refs == 0:
        report.ok("module_registry.yaml 无 archive 路径引用 ✓")
    else:
        report.error(f"module_registry.yaml 有 {archive_refs} 处 archive 引用（应已修复）")


def check_variant_paths_exist(configs: Dict[str, Any], report: CoherenceReport):
    """检查概念注册表中的变体文件路径是否实际存在"""
    registry = configs.get("concept_registry", {})
    concepts = registry.get("concepts", {})
    SRC_DIR = PROJECT_ROOT / "src"

    for concept_key, concept_data in concepts.items():
        canonical = concept_data.get("canonical", {})
        canonical_file = canonical.get("file", "")
        if canonical_file:
            full_path = SRC_DIR / canonical_file
            if not full_path.exists():
                report.error(
                    f"概念 '{concept_key}' canonical 文件不存在: {canonical_file}"
                )

        for variant in concept_data.get("variants", []):
            variant_file = variant.get("file", "")
            if variant_file:
                full_path = SRC_DIR / variant_file
                if not full_path.exists():
                    report.warn(
                        f"概念 '{concept_key}' 变体 '{variant.get('name')}' 文件不存在: {variant_file}"
                    )


# ── 输出 ───────────────────────────────────────────────

def print_report(report: CoherenceReport, quick: bool = False):
    """打印报告"""
    print("=" * 64)
    print("  配置文件联动一致性验证")
    print("=" * 64)

    total = len(report.errors) + len(report.warnings) + len(report.passes)
    print(f"  错误: {len(report.errors)}  警告: {len(report.warnings)}  通过: {len(report.passes)}")
    print("-" * 64)

    if report.errors:
        print(f"\n  🔴 错误 ({len(report.errors)}):")
        for e in report.errors:
            print(f"    ❌ {e}")

    if report.warnings:
        print(f"\n  🟡 警告 ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"    ⚠️  {w}")

    if not quick and report.passes:
        print(f"\n  🟢 通过 ({len(report.passes)}):")
        for p in report.passes[:20]:  # 最多20条
            print(f"    ✅ {p}")
        if len(report.passes) > 20:
            print(f"    ... 以及 {len(report.passes) - 20} 条")

    print("=" * 64)

    if not report.has_errors():
        print("\n  ✅ 所有联动检查通过")
    else:
        print(f"\n  ❌ 存在 {len(report.errors)} 个错误需要修复")


def output_json_report(report: CoherenceReport, output_path: str):
    """输出 JSON 报告"""
    result = {
        "summary": {
            "errors": len(report.errors),
            "warnings": len(report.warnings),
            "passes": len(report.passes),
        },
        "errors": report.errors,
        "warnings": report.warnings,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n  JSON 报告已输出: {output_path}")


# ── 主入口 ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="配置文件联动一致性验证")
    parser.add_argument("--quick", action="store_true",
                        help="仅检查 cross_refs 键名引用")
    parser.add_argument("--ci", action="store_true",
                        help="CI模式，有错误则 exit(1)")
    parser.add_argument("--report", type=str, default=None,
                        help="输出 JSON 报告到指定文件")
    args = parser.parse_args()

    configs = load_all_configs()
    report = CoherenceReport()

    # 1. 检查 cross_refs 键名
    check_cross_refs_keys(configs, report)

    if not args.quick:
        # 2. 检查 canonical 一致性
        check_canonical_consistency(configs, report)

        # 3. 检查 deprecation 覆盖
        check_deprecation_coverage(configs, report)

        # 4. 检查 module_registry archive 引用
        check_module_registry_refs(configs, report)

        # 5. 检查变体文件路径
        check_variant_paths_exist(configs, report)

    print_report(report, quick=args.quick)

    if args.report:
        output_json_report(report, args.report)

    if args.ci and report.has_errors():
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
