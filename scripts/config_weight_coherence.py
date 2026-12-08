# -*- coding: utf-8 -*-
"""
权重-架构配置文件联动一致性验证
=============================================
验证 weight_registry.yaml ↔ cognitive_matrix_assembly.yaml 的交叉引用完整性。

物理分离的两个配置文件必须在运行时协同加载，此脚本确保：
  1. weight_registry cross_refs 中的每个映射在 assembly 中都有对应的组件
  2. assembly 中标记了 weight_source 的组件在 weight_registry 中有对应映射
  3. 孤儿权重（有数据但无组件目标）被明确标注
  4. 孤儿组件（标记了 weight_source 但注册表中无映射）被检测

用途：
  python scripts/config_weight_coherence.py              # 标准检查
  python scripts/config_weight_coherence.py --ci         # CI模式，有问题则exit(1)
  python scripts/config_weight_coherence.py --report     # 输出JSON报告
  python scripts/config_weight_coherence.py --fix-orphans  # 自动补充缺失映射
"""
from __future__ import annotations

import sys
import json
import os
import argparse
from typing import Dict, Any, List, Tuple, Set, Optional
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")


import logging
_logger = logging.getLogger(__name__)
def _resolve_config(name: str, fallback_rel: str) -> str:
    """P327: 优先走配置路由；路由不可用时回退 fallback_rel。"""
    try:
        src = os.path.join(PROJECT_ROOT, "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed:
            return routed
    except Exception as e:
        _logger.warning("_resolve_config 操作失败: %s", e)
    return os.path.join(PROJECT_ROOT, fallback_rel)


WEIGHT_REGISTRY = _resolve_config("weight_registry", "configs/common/weights/weight_registry.yaml")
ASSEMBLY_CONFIG = _resolve_config("cognitive_matrix_assembly", "configs/model/cognitive/cognitive_matrix_assembly.yaml")


def load_yaml(path: str) -> dict:
    """加载 YAML 文件"""
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        print("ERROR: PyYAML 未安装 (pip install pyyaml)")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: 加载 {path} 失败: {e}")
        sys.exit(1)


def extract_assembly_components(assembly: dict) -> Dict[str, Dict[str, Any]]:
    """从 cognitive_matrix_assembly.yaml 提取所有组件及其元信息

    Returns:
        {component_name: {brain_region, section, weight_source, ...}}
    """
    components = {}
    for section_name, section_data in assembly.items():
        if not isinstance(section_data, dict):
            continue
        comp_list = section_data.get("components", [])
        if not isinstance(comp_list, list):
            continue
        for comp in comp_list:
            if not isinstance(comp, dict):
                continue
            name = comp.get("name", "")
            if not name:
                continue
            components[name] = {
                "brain_region": comp.get("brain_region", ""),
                "section": section_name,
                "weight_source": comp.get("weight_source", ""),
                "class_name": comp.get("class_name", ""),
            }
    return components


def check_coherence(registry: dict, assembly_comps: dict) -> dict:
    """执行一致性检查

    Returns:
        {
            "ok": [...],
            "warnings": [...],
            "errors": [...],
            "orphan_weights": [...],
            "orphan_components": [...],
            "stats": {...}
        }
    """
    ok = []
    warnings = []
    errors = []
    orphan_weights = []
    orphan_components = []

    cross_refs = registry.get("cross_refs", {})
    mappings = cross_refs.get("mappings", {})
    registered_orphans = cross_refs.get("orphans", [])
    registered_orphan_names = {o["weight_component"] for o in registered_orphans}

    mapped_weight_names = set(mappings.keys())
    components_with_source = {
        name: info for name, info in assembly_comps.items()
        if info.get("weight_source")
    }

    # 检查1: cross_refs 中的每个映射在 assembly 中有对应组件
    for weight_name, mapping in mappings.items():
        match_mode = mapping.get("match_mode", "exact")
        target = mapping.get("target_component", "")
        if not target:
            errors.append(f"cross_refs.{weight_name}: 缺少 target_component")
            continue

        # inject 模式：组件通过 inject_core() 注入，不作为常规assembly组件存在
        if match_mode == "inject":
            ok.append(f"[OK] {weight_name} → {target} (inject模式，跳过assembly检查)")
            continue

        if target not in assembly_comps:
            errors.append(
                f"cross_refs.{weight_name} → target={target}: "
                f"在 assembly 中不存在此组件"
            )
            continue
        comp_info = assembly_comps[target]
        actual_region = comp_info.get("brain_region", "")
        expected_region = mapping.get("target_brain_region", "")
        if actual_region and expected_region and actual_region != expected_region:
            warnings.append(
                f"cross_refs.{weight_name} → {target}: "
                f"脑区不匹配 (注册表={expected_region}, assembly={actual_region})"
            )
        # 检查 weight_source 双向一致性
        comp_weight_source = comp_info.get("weight_source", "")
        if comp_weight_source and comp_weight_source != weight_name:
            warnings.append(
                f"cross_refs.{weight_name} → {target}: "
                f"weight_source 双向不一致 "
                f"(注册表映射={weight_name}, assembly声明={comp_weight_source})"
            )
        if not comp_weight_source:
            warnings.append(
                f"cross_refs.{weight_name} → {target}: "
                f"assembly 中未声明 weight_source，建议添加以保持双向引用"
            )
        ok.append(f"[OK] {weight_name} → {target} ({comp_info.get('section', '?')}/{actual_region})")

    # 检查2: assembly 中标记了 weight_source 的组件在注册表中有关联
    for comp_name, comp_info in components_with_source.items():
        ws = comp_info["weight_source"]
        if ws not in mapped_weight_names and ws not in registered_orphan_names:
            orphan_components.append({
                "component": comp_name,
                "weight_source": ws,
                "brain_region": comp_info["brain_region"],
                "section": comp_info["section"],
                "issue": "weight_source 在 cross_refs.mappings 和 cross_refs.orphans 中均未找到",
            })
            errors.append(
                f"orphan_component: {comp_name} 声明 weight_source={ws}, "
                f"但在 weight_registry cross_refs 中无对应映射"
            )

    # 检查3: 注册表中映射的权重但 assembly 中无任何组件声明 weight_source
    for weight_name in mapped_weight_names:
        found = False
        for comp_name, comp_info in components_with_source.items():
            if comp_info["weight_source"] == weight_name:
                found = True
                break
        if not found:
            target = mappings[weight_name].get("target_component", "")
            if target not in assembly_comps:
                continue  # 已在检查1中报告
            warnings.append(
                f"cross_refs.{weight_name}: 注册表有映射，"
                f"但 assembly 中 {target} 未声明 weight_source"
            )

    # 检查4: 注册表中有组件但 assembly 和 orphans 都没有
    weight_components = registry.get("components", {})
    for comp_name in weight_components:
        if comp_name in mapped_weight_names or comp_name in registered_orphan_names:
            continue
        # 检查是否已被标记为 deprecated
        sources = weight_components[comp_name].get("sources", [])
        all_deprecated = all(
            s.get("status") in ("archive", "duplicate", "corrupted")
            for s in sources
        )
        if not all_deprecated:
            orphan_weights.append({
                "weight_component": comp_name,
                "description": weight_components[comp_name].get("description", ""),
                "issue": "在 cross_refs 中无映射，也未标记为 orphan",
            })

    # 统计
    stats = {
        "total_cross_ref_mappings": len(mappings),
        "total_assembly_components": len(assembly_comps),
        "components_with_weight_source": len(components_with_source),
        "ok_count": len(ok),
        "warning_count": len(warnings),
        "error_count": len(errors),
        "orphan_weight_count": len(orphan_weights),
        "orphan_component_count": len(orphan_components),
    }

    return {
        "ok": ok,
        "warnings": warnings,
        "errors": errors,
        "orphan_weights": orphan_weights,
        "orphan_components": orphan_components,
        "stats": stats,
    }


def print_report(result: dict):
    """打印可读报告"""
    stats = result["stats"]

    print("=" * 60)
    print("  权重-架构配置联动一致性检查")
    print("=" * 60)

    print(f"\n  [统计]")
    print(f"    cross_refs 映射数: {stats['total_cross_ref_mappings']}")
    print(f"    assembly 总组件数: {stats['total_assembly_components']}")
    print(f"    有 weight_source 的组件: {stats['components_with_weight_source']}")
    print(f"    OK: {stats['ok_count']}  |  警告: {stats['warning_count']}  |  错误: {stats['error_count']}")

    if result["ok"]:
        print(f"\n  [OK] 通过 ({len(result['ok'])}):")
        for item in result["ok"]:
            print(f"    {item}")

    if result["warnings"]:
        print(f"\n  [WARNING] 警告 ({len(result['warnings'])}):")
        for item in result["warnings"]:
            print(f"    WARN: {item}")

    if result["errors"]:
        print(f"\n  [ERROR] 错误 ({len(result['errors'])}):")
        for item in result["errors"]:
            print(f"    ERR:  {item}")

    if result["orphan_weights"]:
        print(f"\n  [ORPHAN] 孤儿权重 — 有数据但无组件目标 ({len(result['orphan_weights'])}):")
        for ow in result["orphan_weights"]:
            print(f"    {ow['weight_component']}: {ow.get('description', '')}")
            print(f"      → {ow['issue']}")

    if result["orphan_components"]:
        print(f"\n  [ORPHAN] 孤儿组件 — 声明了 weight_source 但无映射 ({len(result['orphan_components'])}):")
        for oc in result["orphan_components"]:
            print(f"    {oc['component']} (weight_source={oc['weight_source']})")
            print(f"      → {oc['issue']}")

    print(f"\n{'=' * 60}")
    if result["errors"]:
        print(f"  结论: 发现 {len(result['errors'])} 个错误，请修复")
    else:
        print(f"  结论: 配置联动一致 (warnings={len(result['warnings'])})")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="权重-架构配置联动一致性检查")
    parser.add_argument("--ci", action="store_true", help="CI模式，有错误则exit(1)")
    parser.add_argument("--report", action="store_true", help="输出JSON报告")
    parser.add_argument("--fix-orphans", action="store_true", help="自动补充缺失的权重映射（待实现）")
    args = parser.parse_args()

    # 加载配置
    if not os.path.exists(WEIGHT_REGISTRY):
        print(f"ERROR: weight_registry.yaml 不存在: {WEIGHT_REGISTRY}")
        sys.exit(1)
    if not os.path.exists(ASSEMBLY_CONFIG):
        print(f"ERROR: cognitive_matrix_assembly.yaml 不存在: {ASSEMBLY_CONFIG}")
        sys.exit(1)

    registry = load_yaml(WEIGHT_REGISTRY)
    assembly = load_yaml(ASSEMBLY_CONFIG)
    assembly_comps = extract_assembly_components(assembly)

    # 执行检查
    result = check_coherence(registry, assembly_comps)

    if args.report:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_report(result)

    if args.ci and result["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
