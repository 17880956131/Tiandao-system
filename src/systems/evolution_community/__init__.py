# -*- coding: utf-8 -*-
"""
EvolutionCommunity (进化社区) — 进化社区业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责多 Tiandao 实例的演化生命周期管理（基因池/种群/选择/演化/环境）。

[架构-品牌分离] 本目录是规范入口（arch_name: EvolutionCommunity）。
品牌层 systems.tianqun 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.evolution_community.population import PopulationManager
from systems.evolution_community.gene_pool import GenePool
from systems.evolution_community.selection import SelectionPressure
from systems.evolution_community.evolution import EvolutionEngine
from systems.evolution_community.environment import SharedEnvironment


class EvolutionCommunitySystem(BaseBusinessSystem):
    """进化社区系统 — 多实例演化生命周期统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="evolution_community_system", config=config)

    def _init_components(self) -> None:
        self.population = PopulationManager()
        self.gene_pool = self.population.gene_pool
        self.selection = self.population.selection
        self.evolution = self.population.evolution
        self.environment = self.population.environment
        self.register_component("population", self.population)

    def _bind_components(self) -> None:
        pass


# 向后兼容别名（品牌名 → 中性名）
TianqunSystem = EvolutionCommunitySystem


__all__ = [
    "PopulationManager",
    "GenePool",
    "SelectionPressure",
    "EvolutionEngine",
    "SharedEnvironment",
    "EvolutionCommunitySystem",
    "TianqunSystem",
]
