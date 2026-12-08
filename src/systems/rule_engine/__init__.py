# -*- coding: utf-8 -*-
"""
RuleEngine (规则引擎) — 规则/安全约束 业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责递归安全守护、规则约束、安全边界管理等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: RuleEngine）。
品牌层 systems.tiangui 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.rule_engine.recursive_safety import (
    GuardState,
    GuardCheckResult,
    RecursiveSafetyGuard,
)


class RuleEngineSystem(BaseBusinessSystem):
    """规则引擎系统 — 规则约束统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="tiangui_system", config=config)

    def _init_components(self) -> None:
        self.guard = RecursiveSafetyGuard()
        self.register_component("guard", self.guard)

    def _bind_components(self) -> None:
        pass

    def check_compliance(self, action, context=None):
        """合规检查一站式入口"""
        return self.guard.check(action, context=context)


# 向后兼容别名（品牌名 → 中性名）
TianguiSystem = RuleEngineSystem


__all__ = [
    "GuardState",
    "GuardCheckResult",
    "RecursiveSafetyGuard",
    "RuleEngineSystem",
    "TianguiSystem",
]
