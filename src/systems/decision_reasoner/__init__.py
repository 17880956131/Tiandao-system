# -*- coding: utf-8 -*-
"""
DecisionReasoner (决策推理) — 决策推理业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责决策推理、逻辑分析、结论生成等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: DecisionReasoner）。
品牌层 systems.tianji 仅作向后兼容再导出薄壳。
"""
from __future__ import annotations

from common.L3_0_base import BaseBusinessSystem
from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge

bridge = get_model_system_bridge()


class DecisionReasonerSystem(BaseBusinessSystem):
    """决策推理系统 — 决策推理编排器"""

    def __init__(self, config=None):
        super().__init__(name="decision_reasoner_system", config=config)

    def _init_components(self) -> None:
        pass

    def _bind_components(self) -> None:
        pass

    def infer(self, context: str, sensory_context=None):
        """通过桥接器进行推理决策"""
        return bridge.infer(context, sensory_context=sensory_context)


# 向后兼容别名（品牌名 → 中性名）
TianjiSystem = DecisionReasonerSystem


__all__ = [
    "DecisionReasonerSystem",
    "TianjiSystem",
]
