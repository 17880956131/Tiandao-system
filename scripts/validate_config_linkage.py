#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置联动校验脚本 — 验证五层配置之间的引用完整性

用法:
    python scripts/validate_config_linkage.py          # 基础校验（注册-接线联动）
    python scripts/validate_config_linkage.py --stage  # 包含编排层 stage 校验
    python scripts/validate_config_linkage.py --all    # 全量校验

关联文档: docs/design/CONFIG_LINKAGE_CLOSURE_PLAN.md
"""

import sys
import os
import yaml
import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.L2_0_tools.path.manager import PathManager


import logging
_logger = logging.getLogger(__name__)
class ConfigLinkageValidator:
    """配置联动校验器"""

    # [P327/P2'] 路由名映射：部分配置的注册名并非文件 stem（迁移后采用层级前缀命名）
    _ROUTE_NAMES = {
        "wiring/wiring_l4_functional.yaml": "model_wiring_wiring_l4_functional",
    }

    def __init__(self):
        self.pm = PathManager()
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self._assembly: Dict = {}
        self._assembly_components: Set[str] = set()
        self._assembly_stages: Set[str] = set()

    def _load_yaml(self, rel_path: str) -> Dict:
        """通过 PathManager 加载 YAML 配置"""
        path = self.pm.get_configs_dir() / rel_path
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _name = self._ROUTE_NAMES.get(rel_path, Path(rel_path).stem)
            _routed = get_config_path(_name, required=False)
            if _routed:
                path = Path(_routed)
        except Exception as e:
            _logger.debug("_load_yaml 操作失败: %s", e)
        if not path.exists():
            self.errors.append(f"配置文件不存在: {path}")
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            self.errors.append(f"加载配置失败 {path}: {e}")
            return {}

    def load_assembly(self) -> None:
        """加载 cognitive_matrix_assembly.yaml 并提取组件名和 stage"""
        self._assembly = self._load_yaml("cognitive_matrix_assembly.yaml")

        # 提取所有组件名（包括 matrix_core）
        for key, val in self._assembly.items():
            if key in {"version", "description", "dynamic_activation", "task_modes",
                       "information_flow", "consciousness_space", "state_management"}:
                continue
            # matrix_core / brain_fluid_orchestrator / corpus_callosum 等是顶层对象
            if key in ("matrix_core", "brain_fluid_orchestrator", "corpus_callosum") and isinstance(val, dict):
                name = val.get("name", key)
                self._assembly_components.add(name)
                if val.get("invoke", {}).get("stage"):
                    self._assembly_stages.add(val["invoke"]["stage"])
                continue
            # 脑区分组下的组件列表
            if isinstance(val, dict):
                components = val.get("components", [])
                for comp in components:
                    if isinstance(comp, dict) and "name" in comp:
                        self._assembly_components.add(comp["name"])
                        if comp.get("invoke", {}).get("stage"):
                            self._assembly_stages.add(comp["invoke"]["stage"])

    def validate_wiring_to_assembly(self) -> bool:
        """校验 wiring component_refs 是否都在 assembly 中注册 (R1)"""
        wiring = self._load_yaml("wiring/wiring_l4_functional.yaml")
        if not wiring:
            return False

        ok = True
        all_refs: Set[str] = set()
        # 遍历所有类型的组（algorithm_groups + component_groups + business_groups）
        for section in ["algorithm_groups", "component_groups", "business_groups"]:
            for group_name, group in wiring.get(section, {}).items():
                refs = group.get("component_refs", [])
                for r in refs:
                    if isinstance(r, str):
                        all_refs.add(r)
                    elif isinstance(r, dict) and "name" in r:
                        all_refs.add(r["name"])

        # 去重并校验
        missing = all_refs - self._assembly_components
        if missing:
            self.warnings.append(
                f"[R1] wiring component_refs {len(missing)} 个未在 assembly 注册: {sorted(missing)[:10]}"
            )
            ok = False
        else:
            print(f"  [R1] wiring→assembly: {len(all_refs)} component_refs 全部注册通过")
        return ok

    def _extract_information_flow_stages(self) -> Set[str]:
        """从 cognitive_matrix_assembly.yaml 的 information_flow 中提取所有定义的 stage"""
        stages: Set[str] = set()
        info_flow = self._assembly.get("information_flow", {})

        # serial_stages
        for s in info_flow.get("serial_stages", []):
            if isinstance(s, dict):
                stages.add(s.get("stage", ""))

        # teacher_injection stages
        teacher = info_flow.get("teacher_injection", {})
        for s in teacher.get("stages", []):
            if isinstance(s, dict):
                stages.add(s.get("stage", ""))

        # micro_loop stages (from/to 中的 stage 名称)
        micro = info_flow.get("micro_loop", {})
        for s in micro.get("stages", []):
            if isinstance(s, dict):
                stages.add(s.get("from", ""))
                stages.add(s.get("to", ""))

        return {s for s in stages if s}

    def validate_integration_to_assembly(self) -> bool:
        """校验 module_integration 的 pipeline stage 是否有组件声明 (R2)"""
        integration = self._load_yaml("module_integration.yaml")
        if not integration:
            return False

        ok = True

        # ── R2a: pipeline_stage_bindings 校验 ──
        bindings = integration.get("pipeline_stage_bindings", {})
        bound_stages: Set[str] = set()
        for pname, pdef in bindings.items():
            if isinstance(pdef, dict):
                for s in pdef.get("stages", []):
                    if isinstance(s, str):
                        bound_stages.add(s)
            elif isinstance(pdef, list):
                for s in pdef:
                    if isinstance(s, str):
                        bound_stages.add(s)

        if bound_stages:
            missing_bound = bound_stages - self._assembly_stages
            if missing_bound:
                self.warnings.append(
                    f"[R2a] pipeline_stage_bindings 中 {len(missing_bound)} 个 stage 无组件声明: "
                    f"{sorted(missing_bound)[:10]}"
                )
                ok = False
            else:
                print(f"  [R2a] pipeline_stage_bindings: {len(bound_stages)} 个 stage 全部有组件声明")
        else:
            print("  [R2a] pipeline_stage_bindings 为空，跳过")

        # ── R2b: information_flow brain_regions ↔ assembly 脑区分组一致性 ──
        flow_regions: Set[str] = set()
        info_flow = self._assembly.get("information_flow", {})
        for s in info_flow.get("serial_stages", []):
            if isinstance(s, dict):
                for r in s.get("brain_regions", []):
                    flow_regions.add(r)

        assembly_regions: Set[str] = set()
        for key, val in self._assembly.items():
            if key == "matrix_core" and isinstance(val, dict):
                assembly_regions.add(key)
            elif isinstance(val, dict) and "components" in val:
                assembly_regions.add(key)

        missing_regions = flow_regions - assembly_regions
        if missing_regions:
            self.warnings.append(
                f"[R2b] information_flow 引用 {len(missing_regions)} 个未定义的脑区分组: "
                f"{sorted(missing_regions)}"
            )
            ok = False
        else:
            print(f"  [R2b] information_flow {len(flow_regions)} 个脑区全部分组已定义")

        # 组件声明了但 information_flow 未定义的 stage（扩展 stage，只提示）
        flow_stage_names = self._extract_information_flow_stages()
        extended_stages = self._assembly_stages - flow_stage_names
        if extended_stages:
            print(f"  [R2b] 组件声明了 {len(extended_stages)} 个扩展 stage（不在 information_flow 节点中）: "
                  f"{sorted(extended_stages)[:10]}")

        return ok

    def validate_systems_to_assembly(self) -> bool:
        """校验 systems_overview 的组件引用 (R3)"""
        systems = self._load_yaml("systems/systems_overview.yaml")
        if not systems:
            return False

        ok = True
        all_refs: Set[str] = set()
        # systems_overview.yaml 的顶级键是 systems_overview
        sys_map = systems.get("systems_overview", systems.get("systems", {}))
        for sys_name, sys_def in sys_map.items():
            comps = sys_def.get("components", [])
            for c in comps:
                if isinstance(c, str):
                    all_refs.add(c)
                elif isinstance(c, dict) and "name" in c:
                    all_refs.add(c["name"])

        missing = all_refs - self._assembly_components
        if missing:
            self.warnings.append(
                f"[R3] systems_overview 引用 {len(missing)} 个未注册组件: {sorted(missing)[:10]}"
            )
            ok = False
        else:
            print(f"  [R3] systems→assembly: {len(all_refs)} 引用全部注册通过")
        return ok

    def run(self, check_stage: bool = False, check_all: bool = False) -> bool:
        """运行校验"""
        print("=" * 60)
        print("配置联动校验器 v1.0")
        print("=" * 60)

        print("\n[1] 加载 cognitive_matrix_assembly.yaml ...")
        self.load_assembly()
        print(f"  已注册组件: {len(self._assembly_components)} 个")
        print(f"  已声明 stage: {len(self._assembly_stages)} 个")

        print("\n[2] 校验 wiring→assembly (R1) ...")
        r1_ok = self.validate_wiring_to_assembly()

        if check_stage or check_all:
            print("\n[3] 校验 integration→assembly (R2) ...")
            r2_ok = self.validate_integration_to_assembly()
        else:
            r2_ok = True

        if check_all:
            print("\n[4] 校验 systems→assembly (R3) ...")
            r3_ok = self.validate_systems_to_assembly()
        else:
            r3_ok = True

        print("\n" + "=" * 60)
        print("校验结果汇总")
        print("=" * 60)

        if self.errors:
            print(f"\n错误 ({len(self.errors)} 项):")
            for e in self.errors:
                print(f"  ❌ {e}")

        if self.warnings:
            print(f"\n警告 ({len(self.warnings)} 项):")
            for w in self.warnings:
                print(f"  ⚠️  {w}")

        if not self.errors and not self.warnings:
            print("\n✅ 所有校验通过")
            return True
        elif not self.errors:
            print(f"\n⚠️  校验完成，{len(self.warnings)} 个警告需关注")
            return True
        else:
            print(f"\n❌ 校验失败，{len(self.errors)} 个错误")
            return False


def main():
    parser = argparse.ArgumentParser(description="配置联动校验脚本")
    parser.add_argument("--stage", action="store_true", help="包含编排层 stage 校验")
    parser.add_argument("--all", action="store_true", help="全量校验")
    args = parser.parse_args()

    validator = ConfigLinkageValidator()
    ok = validator.run(check_stage=args.stage, check_all=args.all)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
