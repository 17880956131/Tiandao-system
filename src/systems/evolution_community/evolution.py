# -*- coding: utf-8 -*-
"""演化引擎 (EvolutionEngine) — 变异、交叉、淘汰、新生

P33-4: 管理"进化社区"中的自然选择周期。
每个演化周期：
  1. 评估 fitness（调用 SelectionPressure）
  2. 淘汰 bottom N 个实例
  3. 从 top 实例选择父代配对
  4. 交叉 + 变异产生子代
  5. 给子代注入基因
  6. 初始化子代实例
"""
from __future__ import annotations

import logging
import numpy as np
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field

from .gene_pool import GenePool, GeneEntry
from .selection import SelectionPressure

_logger = logging.getLogger("tianqun.evolution")


class EvolutionEngine:
    """(P37 审计：tianqun 进化引擎。与 L4_0_engines/evolution/variants/pipeline.py 中的 EvolutionEngine 功能重叠，建议评估合并。)
    演化引擎：驱动种群演化的核心

    每个演化周期 = 评估 → 选择 → 变异 → 交叉 → 新生
    """

    _tiandao_meta = {
        "name": "evolution_engine",
        "brain_region": "frontopolar_cortex_evo",
        "brain_function": "额极皮层演化区 — 变异/交叉/新生演化驱动",
        "role": "engine",
        "trainable": False,
        "call_method": "run_evolution_cycle",
        "description": "种群演化周期驱动，变异+交叉+淘汰+新生",
    }

    def __init__(self,
                 gene_pool: Optional[GenePool] = None,
                 selection: Optional[SelectionPressure] = None,
                 mutation_rate_base: float = 0.03,
                 mutation_rate_range: tuple = (0.01, 0.08),
                 crossover_prob: float = 0.7,
                 elite_count: int = 1,
                 ):
        self.gene_pool = gene_pool if gene_pool is not None else GenePool()
        self.selection = selection if selection is not None else SelectionPressure()
        self.mutation_rate_base = mutation_rate_base
        self.mutation_rate_range = mutation_rate_range
        self.crossover_prob = crossover_prob
        self.elite_count = elite_count
        self._evolution_round: int = 0

    def run_evolution_cycle(self,
                            instances: Dict[str, Any],
                            instance_states: Dict[str, Dict[str, Any]],
                            instance_factory: Callable[[str, int, Optional[GeneEntry]], Any],
                            current_tick: int) -> Dict[str, Any]:
        """执行一次完整的演化周期

        Args:
            instances: {instance_id: assembler_instance}
            instance_states: {instance_id: {eci, energy_budget, ...}}
            instance_factory: (instance_id, generation, gene) -> new_assembler
            current_tick: 当前全局 tick

        Returns:
            {
                "round": int,
                "survivors": [instance_id],
                "eliminated": [instance_id],
                "newborns": [instance_id],
                "top_fitness": float,
                "avg_fitness_before": float,
                "avg_fitness_after": float,
            }
        """
        self._evolution_round += 1

        # Step 1: 评估 fitness
        survivors, eliminated = self.selection.evaluate_population(
            instance_states, current_tick
        )

        # 精英保护：确保至少 elite_count 个存活
        if len(survivors) < self.elite_count:
            if len(survivors) == 0:
                # [P494 修复] 空种群是演化社区正常初始态（尚未繁殖实例），
                # 降级为 debug 消除每 tick ×62 的 "存活0<精英1" 告警噪音。
                _logger.debug("演化种群尚未初始化（存活0），跳过本轮淘汰（正常初始态）")
            else:
                _logger.warning("存活数(%d) < 精英数(%d)，跳过淘汰", len(survivors), self.elite_count)
            return self._empty_cycle_result(survivors, [])

        # Step 2: 提取留存基因
        for iid in survivors:
            if iid in instances:
                state = instance_states.get(iid, {})
                fitness = self.selection.compute_fitness(state)
                # [P498 阶段1①] 共享单例装配下 identity 存独立状态（_instance_identities → instance_states），
                # 实例自身无 _identity（避免共享实例串扰）；两条路径兼容读取。
                identity = getattr(instances[iid], '_identity', None) or state.get("identity")
                gen_num = identity.generation if hasattr(identity, 'generation') else 1
                self.gene_pool.extract_gene(
                    instance_id=iid,
                    assembler=instances[iid],
                    generation=gen_num,
                    fitness=fitness,
                )

        # Step 3: 淘汰低分实例
        for iid in eliminated:
            self.gene_pool.remove_gene(iid)
            if iid in instances:
                del instances[iid]
            if iid in instance_states:
                del instance_states[iid]

        # Step 4: 选择父代配对 (top performers)
        top_genes = self.gene_pool.get_top_genes(4)
        if len(top_genes) < 2:
            _logger.warning("基因池不足(%d)，无法配对繁殖", len(top_genes))
            return self._empty_cycle_result(survivors, eliminated)

        # Step 5: 产生子代（新生数量 = 淘汰数量 + 精英保障）
        newborns = []
        newborn_count = max(1, len(eliminated))

        for i in range(newborn_count):
            # 随机选两个不同的父代
            parents = np.random.choice(top_genes, size=2, replace=False)
            pa, pb = parents[0], parents[1]

            child_id = f"Tiandao-G{self.gene_pool.generation}-R{self._evolution_round}-N{i+1}"

            # 交叉
            if np.random.random() < self.crossover_prob:
                alpha = np.random.uniform(0.3, 0.7)
                child_gene = self.gene_pool.crossover(pa, pb, child_id, alpha)
            else:
                # 直接继承 fitter 父代
                child_gene = GeneEntry(
                    instance_id=child_id,
                    generation=pa.generation + 1,
                    parent_ids=[pa.instance_id, pb.instance_id],
                    fitness=0.0,
                    parameters={k: v for k, v in (pa.parameters or {}).items()},
                    metadata={"source": "inherit", "parent": pa.instance_id},
                )

            if child_gene is None:
                continue

            # 变异（基于父代 avg fitness）
            avg_fitness = (pa.fitness + pb.fitness) / 2.0
            mutation_rate = self.mutation_rate_base * (1.0 + (0.5 - avg_fitness))
            mutation_rate = max(self.mutation_rate_range[0],
                               min(self.mutation_rate_range[1], mutation_rate))
            child_gene.fitness = avg_fitness * 0.7  # 初始 fitness 约父代均值的 70%
            child_gene = self.gene_pool.mutate(child_gene, mutation_rate)

            # Step 6: 创建子代实例并注入基因
            try:
                child_instance = instance_factory(child_id, child_gene.generation, child_gene)
                if child_instance is not None:
                    self.gene_pool.inject_gene(child_gene, child_instance)
                    instances[child_id] = child_instance
                    newborns.append(child_id)
                    _logger.info("新生: %s (父: %s × %s, mut=%.4f)",
                                 child_id, pa.instance_id, pb.instance_id, mutation_rate)
            except Exception as e:
                _logger.warning("子代创建失败(%s): %s", child_id, e)

        # Step 7: 推进世代
        self.gene_pool.advance_generation()

        # 统计
        avg_before = 0.0
        avg_after = 0.0
        if instance_states:
            all_fitness = [self.selection.compute_fitness(s) for s in instance_states.values()]
            avg_after = float(np.mean(all_fitness)) if all_fitness else 0.0

        return {
            "round": self._evolution_round,
            "tick": current_tick,
            "survivors": survivors,
            "eliminated": eliminated,
            "newborns": newborns,
            "top_fitness": float(top_genes[0].fitness) if top_genes else 0.0,
            "avg_fitness_after": round(avg_after, 4),
            "gene_pool_size": self.gene_pool.active_count,
            "generation": self.gene_pool.generation,
        }

    def _empty_cycle_result(self, survivors, eliminated) -> Dict[str, Any]:
        return {
            "round": self._evolution_round,
            "survivors": survivors,
            "eliminated": eliminated,
            "newborns": [],
            "top_fitness": 0.0,
            "avg_fitness_after": 0.0,
            "gene_pool_size": self.gene_pool.active_count,
            "generation": self.gene_pool.generation,
        }

    @property
    def evolution_round(self) -> int:
        return self._evolution_round
