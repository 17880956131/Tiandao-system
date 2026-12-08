# -*- coding: utf-8 -*-
"""
MonitoringLayer (监控层) — 监控/可视化业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责流轨迹监控、安全守护、可视化监测等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: MonitoringLayer）。
品牌层 systems.tianyan 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.monitoring_layer.neuro_guard import (
    FlowTrajectoryPoint,
    GuardResult,
    NeuroGuard,
)
from systems.monitoring_layer.visualizer import (
    VisualizerPlugin,
    VisualizerRegistry,
    VisualizerConfig,
    PluginCategory,
)


class MonitoringLayerSystem(BaseBusinessSystem):
    """监控层系统 — 神经流轨迹监控与安全守护 + 可视化"""

    def __init__(self, config=None):
        super().__init__(name="monitoring_layer_system", config=config)

    def _init_components(self) -> None:
        self.neuro_guard = NeuroGuard()
        self.visualizer = VisualizerRegistry()
        self.register_component("neuro_guard", self.neuro_guard)
        self.register_component("visualizer", self.visualizer)

    def _bind_components(self) -> None:
        pass


# 向后兼容别名（品牌名 → 中性名）
TianyanSystem = MonitoringLayerSystem


__all__ = [
    "FlowTrajectoryPoint",
    "GuardResult",
    "NeuroGuard",
    "VisualizerPlugin",
    "VisualizerRegistry",
    "VisualizerConfig",
    "PluginCategory",
    "MonitoringLayerSystem",
    "TianyanSystem",
]
