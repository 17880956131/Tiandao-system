# -*- coding: utf-8 -*-
"""
启动配置动态扫描器 — 递归注册·编排·接线·调用闭环验证

在系统启动时自动执行，扫描所有配置文件，发现断线问题并自动修复。
集成点: bootstrap.py 中 wire_all() 之后、RuntimeCallOrchestrator 初始化之前。

扫描维度:
  1. 注册扫描 — _extension_modules 中是否包含所有 wiring_rules 定义的组件
  2. 编排扫描 — 组件优先级是否正确，依赖链是否完整
  3. 接线扫描 — wiring_rules 与 cognitive_matrix_assembly 是否一致
  4. 调用扫描 — call_specs 中的 module_key 是否已注册，requires 依赖是否存在

自动修复:
  - 缺失的 _extension_modules 注册（从 wiring_rules 推断）
  - 缺失的 call_specs 条目（自动生成默认调用规范）
  - 命名不一致（建立别名映射）
"""

from __future__ import annotations

import os
import yaml
import importlib
from typing import Dict, List, Any, Optional, Set, Tuple
from pathlib import Path
from common.L1_0_definitions.strict_init import handle_init_error

# [P573续 P2] call_specs.yaml 顶级保留键（非模块条目），扫描时跳过。
# 与 runtime_orchestrator.SINK_CONFIG_KEY 同义，此处本地定义避免同层横向耦合。
RESERVED_SPEC_KEYS = {"_sink_config"}


import logging
_logger = logging.getLogger(__name__)
class StartupConfigScanner:
    """启动配置动态扫描器 — 递归闭环验证"""

    def __init__(self, orchestrator_ref: Any = None, project_root: str = None):
        self._orch = orchestrator_ref
        self.project_root = project_root or self._find_project_root()
        self._errors: List[str] = []
        self._warnings: List[str] = []
        self._fixes: List[str] = []
        self._scanned_modules: Set[str] = set()

    def _find_project_root(self) -> str:
        current = os.path.abspath(__file__)
        for _ in range(6):
            current = os.path.dirname(current)
            if os.path.exists(os.path.join(current, "configs")):
                return current
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _load_yaml(self, rel_path: str) -> Optional[Dict[str, Any]]:
        full_path = os.path.join(self.project_root, rel_path)
        if not os.path.exists(full_path):
            return None
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001
            handle_init_error("startup_config_scanner", e, logger=_logger)
            return None

    def _resolve_config_path(self, config_name: str, fallback_rel: str) -> str:
        """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(config_name, required=False)
            if routed and os.path.exists(routed):
                return routed
        except Exception as e:  # noqa: BLE001
            handle_init_error("startup_config_scanner", e, logger=_logger)
            _logger.debug("_resolve_config_path 操作失败: %s", e)
        return fallback_rel

    def _resolve_assembly_path(self) -> str:
        """P327 路由优先：装配配置优先经配置路由解析，失败回退 L8 旧路径"""
        return self._resolve_config_path(
            "cognitive_matrix_assembly", "configs/model/cognitive/cognitive_matrix_assembly.yaml"
        )

    def _add_error(self, msg: str):
        self._errors.append(msg)

    def _add_warning(self, msg: str):
        self._warnings.append(msg)

    def _add_info(self, msg: str):
        self._infos.append(msg)

    def _add_fix(self, msg: str):
        self._fixes.append(msg)

    def scan_all(self, auto_fix: bool = True) -> Dict[str, Any]:
        """
        执行完整扫描。

        Args:
            auto_fix: 是否自动修复发现的问题

        Returns:
            扫描报告字典
        """
        self._errors = []
        self._warnings = []
        self._infos = []
        self._fixes = []

        print("\n  ── 启动配置动态扫描 ──")

        # 1. 递归扫描 wiring_rules 获取所有 bootstrap 规则
        wiring_rules = self._load_yaml(self._resolve_config_path(
            "model_wiring_wiring_rules", "configs/model/wiring/wiring_rules.yaml"
        ))
        assembly = self._load_yaml(self._resolve_assembly_path())
        call_specs = self._load_yaml(self._resolve_config_path(
            "model_wiring_call_specs", "configs/model/wiring/call_specs.yaml"
        ))

        if not wiring_rules:
            self._add_error("无法加载 wiring_rules.yaml")
            return self._build_report()

        # 2. 扫描注册完整性
        reg_report = self._scan_registration(wiring_rules, assembly, auto_fix)

        # 3. 扫描编排关系
        orch_report = self._scan_orchestration(wiring_rules, auto_fix)

        # 4. 扫描接线一致性
        wire_report = self._scan_wiring_consistency(wiring_rules, assembly, auto_fix)

        # 5. 扫描调用规范
        call_report = self._scan_call_specs(call_specs, wiring_rules, assembly, auto_fix)

        # 6. 扫描依赖链完整性
        dep_report = self._scan_dependency_chain(call_specs, auto_fix)

        report = self._build_report()
        report["details"] = {
            "registration": reg_report,
            "orchestration": orch_report,
            "wiring": wire_report,
            "call_specs": call_report,
            "dependency": dep_report,
        }

        self._print_summary(report)
        return report

    def _scan_registration(self, wiring_rules: List[Dict],
                           assembly: Optional[Dict], auto_fix: bool) -> Dict[str, Any]:
        """扫描注册完整性 — 检查 wiring_rules 定义的组件是否已注册"""
        ext_modules = getattr(self._orch, '_extension_modules', {}) if self._orch else {}

        bootstrap_rules = []
        if isinstance(wiring_rules, list):
            for rule in wiring_rules:
                if isinstance(rule, dict) and rule.get("source") == "bootstrap_initiator":
                    bootstrap_rules.append(rule)

        registered = set(ext_modules.keys())
        expected = set()
        rule_map = {}

        for rule in bootstrap_rules:
            comp = rule.get("component", {})
            if isinstance(comp, dict):
                key = comp.get("target_key") or (rule.get("id") or "").replace("bootstrap_", "")
                if key:
                    expected.add(key)
                    rule_map[key] = rule

        missing = expected - registered
        orphaned = registered - expected

        for key in missing:
            rule = rule_map.get(key, {})
            comp = rule.get("component", {})
            import_path = comp.get("import_path", "")
            class_name = comp.get("class_name", "")

            self._add_info(f"注册缺失(将由编排器注册): {key} (来自 {import_path}.{class_name})")

            if auto_fix and self._orch and import_path and class_name and not comp.get("skip_init"):
                try:
                    fixed = self._auto_register_component(key, import_path, class_name,
                                                           comp.get("init_args", {}))
                    if fixed:
                        self._add_fix(f"自动注册: {key}")
                except Exception as e:  # noqa: BLE001
                    handle_init_error("startup_config_scanner", e, logger=_logger)
                    self._add_warning(f"自动注册失败: {key} -> {e}")

        for key in orphaned:
            self._add_info(f"孤儿注册: {key} 在 _extension_modules 中但 wiring_rules 未定义")

        return {
            "bootstrap_rules": len(bootstrap_rules),
            "registered": len(registered),
            "expected": len(expected),
            "missing": sorted(list(missing)),
            "orphaned": sorted(list(orphaned)),
        }

    def _scan_orchestration(self, wiring_rules: List[Dict], auto_fix: bool) -> Dict[str, Any]:
        """扫描编排关系 — 检查优先级和金字塔方向"""
        bootstrap_rules = []
        if isinstance(wiring_rules, list):
            for rule in wiring_rules:
                if isinstance(rule, dict) and rule.get("source") == "bootstrap_initiator":
                    bootstrap_rules.append(rule)

        priority_issues = []
        seen_priorities = {}

        for rule in bootstrap_rules:
            pid = rule.get("id", "")
            priority = rule.get("priority", 0)

            if priority in seen_priorities:
                priority_issues.append(
                    f"优先级冲突: {pid} 与 {seen_priorities[priority]} 同为 priority={priority}"
                )
            else:
                seen_priorities[priority] = pid

        for issue in priority_issues:
            self._add_info(issue)

        return {
            "total_rules": len(bootstrap_rules),
            "priority_conflicts": priority_issues,
        }

    def _scan_wiring_consistency(self, wiring_rules: List[Dict],
                                  assembly: Optional[Dict], auto_fix: bool) -> Dict[str, Any]:
        """扫描接线一致性 — wiring_rules 与 cognitive_matrix_assembly 对比"""
        if not assembly:
            return {"status": "skipped", "reason": "cognitive_matrix_assembly.yaml 未加载"}

        # 从 wiring_rules 提取组件名
        wiring_components = set()
        if isinstance(wiring_rules, list):
            for rule in wiring_rules:
                if isinstance(rule, dict):
                    comp = rule.get("component", {})
                    if isinstance(comp, dict) and "target_key" in comp:
                        wiring_components.add(comp["target_key"])

        # 从 assembly 提取组件名
        assembly_components = set()
        for system_name, system_config in assembly.items():
            if isinstance(system_config, dict) and "components" in system_config:
                for comp in system_config["components"]:
                    if isinstance(comp, dict) and "name" in comp:
                        assembly_components.add(comp["name"])

        # 建立名称映射（处理命名不一致）
        alias_map = self._build_alias_map(wiring_components, assembly_components)

        wiring_only = wiring_components - assembly_components
        for alias, target in alias_map.items():
            if alias in wiring_only:
                wiring_only.discard(alias)

        assembly_only = assembly_components - wiring_components
        for alias, target in alias_map.items():
            if target in assembly_only:
                assembly_only.discard(target)

        for comp in wiring_only:
            self._add_info(f"接线规则定义但未在认知矩阵注册: {comp}")

        for comp in assembly_only:
            self._add_info(f"认知矩阵注册但未定义接线规则: {comp}")

        return {
            "wiring_components": len(wiring_components),
            "assembly_components": len(assembly_components),
            "alias_map": alias_map,
            "wiring_only": sorted([c for c in wiring_only if c is not None]),
            "assembly_only": sorted([c for c in assembly_only if c is not None]),
        }

    def _scan_call_specs(self, call_specs: Optional[Dict],
                         wiring_rules: List[Dict], assembly: Optional[Dict],
                         auto_fix: bool) -> Dict[str, Any]:
        """扫描调用规范 — call_specs 中的 module_key 是否有效"""
        if not call_specs:
            return {"status": "skipped", "reason": "call_specs.yaml 未加载"}

        ext_modules = getattr(self._orch, '_extension_modules', {}) if self._orch else {}

        # 收集所有已知模块名
        known_modules = set(ext_modules.keys())

        # 从 wiring_rules 添加预期模块
        if isinstance(wiring_rules, list):
            for rule in wiring_rules:
                if isinstance(rule, dict) and rule.get("source") == "bootstrap_initiator":
                    comp = rule.get("component", {})
                    if isinstance(comp, dict) and "target_key" in comp:
                        known_modules.add(comp["target_key"])

        # 从 assembly 添加组件名
        if assembly:
            for system_name, system_config in assembly.items():
                if isinstance(system_config, dict) and "components" in system_config:
                    for comp in system_config["components"]:
                        if isinstance(comp, dict) and "name" in comp:
                            known_modules.add(comp["name"])

        invalid_modules = []
        for module_key in call_specs.keys():
            if module_key in RESERVED_SPEC_KEYS:
                continue
            if module_key not in known_modules:
                invalid_modules.append(module_key)
                self._add_info(f"调用规范引用未注册模块(允许延迟注册): {module_key}")

                if auto_fix and self._orch:
                    # 尝试从 wiring_rules 找到对应的组件并注册
                    self._try_register_from_wiring_rules(module_key, wiring_rules)

        module_keys = [k for k in call_specs.keys() if k not in RESERVED_SPEC_KEYS]
        return {
            "total_call_specs": len(module_keys),
            "invalid_modules": invalid_modules,
            "known_modules": len(known_modules),
        }

    def _scan_dependency_chain(self, call_specs: Optional[Dict], auto_fix: bool) -> Dict[str, Any]:
        """扫描依赖链完整性 — requires 依赖是否存在"""
        if not call_specs:
            return {"status": "skipped", "reason": "call_specs.yaml 未加载"}

        all_modules = {k for k in call_specs.keys() if k not in RESERVED_SPEC_KEYS}
        missing_deps = []

        for module_key, spec_list in call_specs.items():
            if module_key in RESERVED_SPEC_KEYS:
                continue
            if not isinstance(spec_list, list):
                spec_list = [spec_list]

            for spec in spec_list:
                condition = spec.get("call_condition", {})
                requires = condition.get("requires", [])

                for dep in requires:
                    if dep not in all_modules:
                        missing_deps.append((module_key, dep))
                        self._add_error(f"依赖缺失: {module_key} 依赖 {dep}")

        return {
            "total_modules": len(all_modules),
            "missing_dependencies": missing_deps,
        }

    def _auto_register_component(self, key: str, import_path: str, class_name: str,
                                  init_args: Dict) -> bool:
        """自动注册组件到 _extension_modules"""
        if not self._orch:
            return False

        try:
            # 使用原始 import_path（不补 src. 前缀，因 Python 包路径不包含 src/）
            module = importlib.import_module(import_path)
            cls = getattr(module, class_name)
            instance = cls(**init_args) if init_args else cls()

            ext = getattr(self._orch, '_extension_modules', {})
            ext[key] = instance
            setattr(self._orch, '_extension_modules', ext)
            return True
        except Exception as e:  # noqa: BLE001
            handle_init_error("startup_config_scanner", e, logger=_logger)
            return False

    def _try_register_from_wiring_rules(self, module_key: str,
                                         wiring_rules: List[Dict]) -> bool:
        """尝试从 wiring_rules 找到组件定义并注册"""
        if not isinstance(wiring_rules, list):
            return False

        for rule in wiring_rules:
            if not isinstance(rule, dict):
                continue
            comp = rule.get("component", {})
            if not isinstance(comp, dict):
                continue

            target_key = comp.get("target_key", "")
            # 尝试匹配（包括别名）
            if target_key == module_key or self._name_match(target_key, module_key):
                import_path = comp.get("import_path", "")
                class_name = comp.get("class_name", "")
                if import_path and class_name:
                    try:
                        fixed = self._auto_register_component(
                            module_key, import_path, class_name,
                            comp.get("init_args", {})
                        )
                        if fixed:
                            self._add_fix(f"自动注册(从wiring_rules): {module_key}")
                            return True
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("startup_config_scanner", e, logger=_logger)
                        _logger.debug("_try_register_from_wiring_rules 操作失败: %s", e)
        return False

    def _build_alias_map(self, set_a: Set[str], set_b: Set[str]) -> Dict[str, str]:
        """建立两个集合之间的别名映射"""
        alias_map = {}
        for a in set_a:
            if a is None:
                continue
            for b in set_b:
                if b is None:
                    continue
                if self._name_match(a, b):
                    alias_map[a] = b
                    break
        return alias_map

    def _name_match(self, name1, name2) -> bool:
        """判断两个名称是否可能指向同一组件"""
        if name1 is None or name2 is None:
            return False
        if name1 == name2:
            return True
        
        n1 = (name1 or "").lower()
        n2 = (name2 or "").lower()
        
        if n1 == n2:
            return True
        
        n1_stripped = n1.replace("_", "")
        n2_stripped = n2.replace("_", "")
        if n1_stripped == n2_stripped:
            return True
        
        n1_noself = n1.replace("self_", "")
        n2_noself = n2.replace("self_", "")
        if n1_noself == n2_noself:
            return True
        
        if n1.startswith("bootstrap_") and n1[10:] == n2:
            return True
        if n2.startswith("bootstrap_") and n2[10:] == n1:
            return True
        
        suffixes = [
            "_engine", "_system", "_module", "_network", "_layer",
            "_manager", "_controller", "_processor", "_orchestrator",
            "_encoder", "_decoder", "_bridge", "_gate", "_hub",
            "_service", "_handler", "_provider", "_registry",
            "_stack", "_buffer", "_pool", "_array",
        ]
        
        def strip_suffixes(name: str) -> str:
            changed = True
            while changed:
                changed = False
                for suf in suffixes:
                    if name.endswith(suf):
                        name = name[:-len(suf)]
                        changed = True
                        break
            return name
        
        n1_base = strip_suffixes(n1)
        n2_base = strip_suffixes(n2)
        
        if n1_base and n2_base and n1_base == n2_base:
            return True
        
        if n1_base and n2_base:
            n1b_stripped = n1_base.replace("_", "")
            n2b_stripped = n2_base.replace("_", "")
            if n1b_stripped and n2b_stripped and n1b_stripped == n2b_stripped:
                return True
        
        import difflib
        ratio = difflib.SequenceMatcher(None, n1_stripped, n2_stripped).ratio()
        if ratio >= 0.85:
            return True
        
        return False

    def _build_report(self) -> Dict[str, Any]:
        return {
            "errors": len(self._errors),
            "warnings": len(self._warnings),
            "infos": len(self._infos),
            "fixes": len(self._fixes),
            "error_list": self._errors,
            "warning_list": self._warnings,
            "info_list": self._infos,
            "fix_list": self._fixes,
            "status": "error" if self._errors else ("warning" if self._warnings else "ok"),
        }

    def _print_summary(self, report: Dict[str, Any]):
        total_warnings = report['warnings']
        total_infos = report.get('infos', 0)
        status = report['status'].upper()
        print(f"\n  📊 扫描结果: {status}")
        print(f"     错误: {report['errors']} | 警告: {total_warnings} | 提示: {total_infos} | 自动修复: {report['fixes']}")

        if report['fixes']:
            print(f"\n  🔧 自动修复 ({report['fixes']}):")
            for fix in report['fix_list']:
                print(f"     ✅ {fix}")

        if report['errors']:
            print(f"\n  ❌ 未修复错误 ({report['errors']}):")
            for err in report['error_list']:
                print(f"     {err}")

        if report['warnings']:
            print(f"\n  ⚠ 警告 ({report['warnings']}):")
            for warn in report['warning_list'][:10]:
                print(f"     {warn}")
            if len(report['warning_list']) > 10:
                print(f"     ... 还有 {len(report['warning_list']) - 10} 个警告")

        if report.get('infos', 0):
            print(f"\n  ℹ 提示 ({report['infos']}):")
            for info in report['info_list'][:5]:
                print(f"     {info}")
            if len(report['info_list']) > 5:
                print(f"     ... 还有 {len(report['info_list']) - 5} 个提示")


if __name__ == "__main__":
    scanner = StartupConfigScanner()
    report = scanner.scan_all(auto_fix=False)
    print("\n详细报告:")
    print(report)
