# -*- coding: utf-8 -*-
"""
天群 (Tianqun) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.evolution_community (arch_name: EvolutionCommunity)

底层代码应使用中性名:
    from systems.evolution_community import EvolutionCommunitySystem, PopulationManager
"""
from systems.evolution_community import *  # noqa: F401,F403
from systems.evolution_community import __all__  # noqa: F401

from systems.evolution_community import (  # noqa: F401
    PopulationManager,
    GenePool,
    SelectionPressure,
    EvolutionEngine,
    SharedEnvironment,
    EvolutionCommunitySystem,
    TianqunSystem,
)
