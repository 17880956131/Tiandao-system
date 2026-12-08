# -*- coding: utf-8 -*-
"""
PerceptionGateway (感知网关) — 感知/视觉/网络 业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责视觉感知、网络搜索、社交渠道接入、MCP 网关等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: PerceptionGateway）。
品牌层 systems.tianwang 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.perception_gateway.neuro import (
    NeuroPerception,
    NeuroTianwang,
    NeuroVisualState,
)
from systems.perception_gateway.mcp_gateway import (
    PerceptionMCPGateway,
    TianWangMCPGateway,
)


class PerceptionGatewaySystem(BaseBusinessSystem):
    """感知网关系统 — 感知/视觉/网络统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="perception_gateway_system", config=config)

    def _init_components(self) -> None:
        self.neuro_perception = NeuroPerception()
        self.mcp_gateway = PerceptionMCPGateway()
        self.register_component("neuro_perception", self.neuro_perception)
        self.register_component("mcp_gateway", self.mcp_gateway)

    def _bind_components(self) -> None:
        pass


# 向后兼容别名（品牌名 → 中性名）
TianwangSystem = PerceptionGatewaySystem
NeuroTianwang = NeuroPerception
TianWangMCPGateway = PerceptionMCPGateway


__all__ = [
    "NeuroPerception",
    "NeuroVisualState",
    "NeuroTianwang",
    "TianWangMCPGateway",
    "PerceptionGatewaySystem",
    "TianwangSystem",
    "PerceptionMCPGateway",
]
