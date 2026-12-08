# -*- coding: utf-8 -*-
"""
天矛 (Tianmao) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.offense_layer (arch_name: OffenseLayer)

底层代码应使用中性名:
    from systems.offense_layer import OffenseLayerSystem, TianmaoSpear
"""
from systems.offense_layer import *  # noqa: F401,F403
from systems.offense_layer import __all__  # noqa: F401

from systems.offense_layer import (  # noqa: F401
    TianmaoSpear,
    CognitiveAnomaly,
    CognitiveAnomalyDetector,
    AIVirusDefenseOrchestrator,
    OffenseLayerSystem,
    TianmaoSystem,
)
