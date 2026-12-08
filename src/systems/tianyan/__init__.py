# -*- coding: utf-8 -*-
"""
天眼 (Tianyan) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.monitoring_layer (arch_name: MonitoringLayer)

底层代码应使用中性名:
    from systems.monitoring_layer import MonitoringLayerSystem, NeuroGuard
"""
from systems.monitoring_layer import *  # noqa: F401,F403
from systems.monitoring_layer import __all__  # noqa: F401

from systems.monitoring_layer import (  # noqa: F401
    FlowTrajectoryPoint,
    GuardResult,
    NeuroGuard,
    VisualizerPlugin,
    VisualizerRegistry,
    VisualizerConfig,
    PluginCategory,
    MonitoringLayerSystem,
    TianyanSystem,
)
