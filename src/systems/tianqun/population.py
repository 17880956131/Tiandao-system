# -*- coding: utf-8 -*-
"""天群 population — 品牌层向后兼容薄壳

规范入口: systems.evolution_community.population
"""
from systems.evolution_community.population import *  # noqa: F401,F403
from systems.evolution_community.population import (  # noqa: F401
    PopulationManager,
    GenePool,
    GeneEntry,
    SelectionPressure,
    EvolutionEngine,
    SharedEnvironment,
)
