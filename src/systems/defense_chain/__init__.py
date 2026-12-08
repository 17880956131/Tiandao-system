# -*- coding: utf-8 -*-
"""
DefenseChain (防御链) — 防御/加密业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责防御保护、数据加密、安全加固等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: DefenseChain）。
品牌层 systems.tiandun 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.defense_chain.shield import TiandunShield


class DefenseChainSystem(BaseBusinessSystem):
    """防御链系统 — 防御保护统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="defense_chain_system", config=config)

    def _init_components(self) -> None:
        self.shield = TiandunShield()
        self.register_component("shield", self.shield)

    def _bind_components(self) -> None:
        pass

    def protect(self, data, context=None):
        """一站式保护入口"""
        filtered = self.shield.filter_input(data, context=context)
        result = self.shield.apply_rate_limit(
            context.get('requester', 'unknown') if context else 'unknown')
        return {"filtered": filtered, "rate_limited": not result}


# 向后兼容别名（品牌名 → 中性名）
TiandunSystem = DefenseChainSystem


__all__ = [
    "TiandunShield",
    "DefenseChainSystem",
    "TiandunSystem",
]
