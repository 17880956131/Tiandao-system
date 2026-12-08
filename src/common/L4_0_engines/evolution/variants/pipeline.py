# -*- coding: utf-8 -*-
"""天道进化引擎 — A类接线型（保留：管道定义）

接线模式: 管道路由
保留原因: GEP进化管道含完整Collect→Signals→Select→Mutate→Dispatch逻辑，属接线+算法混合

Evolver GEP Pipeline

进化引擎核心 — Evolver evolve.js Pipeline

完整管道:
  Collect(metrics) → Signals(extract) → Enrich(基因匹配)
    → Select(选择适应基因) → Mutate(变异+策略决策)
      → Dispatch(执行+评分+记录Capsule)

Evolver 守护进程循环:
  while running:
    metrics = collect()
    pipeline = Collect→Signals→Enrich→Select→Mutate→Dispatch
    if idleWindow: OMLS_idle_explore()
    adaptive_sleep()
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Any, Dict

from common.L1_0_definitions.types.evolution_types import StrategyMode
from .signals import SignalExtractor
from .mutator import AdaptiveMutator
from .fitness import MultiFitnessEvaluator
from .genebank import GeneBank


class EvolutionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。EvolutionEngine(L4)是进化引擎核心，Evolver GEP Pipeline。与tianqun/evolution.py中的EvolutionEngine功能重叠，建议评估合并。)
    进化引擎核心 — Evolver GEP Pipeline"""

    def __init__(self, gene_bank: GeneBank = None,
                 strategy: StrategyMode = StrategyMode.BALANCED):
        self.bank = gene_bank or GeneBank()
        self.mutator = AdaptiveMutator(strategy=strategy)
        self.evaluator = MultiFitnessEvaluator()
        self.signals = SignalExtractor()
        self._running = False
        self._iteration = 0
        self._idle_count = 0
        self._sleep_ms = 1000
        self._min_sleep_ms = 1000
        self._idle_threshold_ms = 5000

    def step(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        self._iteration += 1

        extracted_signals = self.signals.extract(metrics)
        self.mutator.update_phase(metrics)

        category = self.mutator.decide_category(extracted_signals, metrics)
        selected_genes = self.bank.select_genes(
            extracted_signals, self.mutator.strategy, max_genes=5
        )

        mutation_rate = self.mutator.compute_mutation_rate(
            metrics.get("gradient_norm", 0.5)
        )
        crossover_rate = self.mutator.compute_crossover_rate()

        fitness = self.evaluator.evaluate(metrics)

        for gene in selected_genes[:1]:
            status = "success" if fitness["total"] >= 0.5 else "partial"
            self.bank.record_capsule(
                gene.id,
                signals=[s.key for s in extracted_signals],
                score=fitness["total"],
                status=status,
                summary=f"[{category.value}] {gene.name}: {fitness['total']:.3f}",
            )

        if fitness["total"] >= 0.8 and metrics.get("gap", 0.5) < 0.1:
            self._idle_count += 1
        else:
            self._idle_count = 0

        return {
            "iteration": self._iteration,
            "category": category.value,
            "selected_genes": [g.name for g in selected_genes],
            "fitness": fitness,
            "signals": [(s.key, round(s.strength, 2)) for s in extracted_signals],
            "signal_count": len(extracted_signals),
            "strategy": self.mutator.strategy_params,
            "mutation_rate": mutation_rate,
            "crossover_rate": crossover_rate,
            "gene_bank": self.bank.get_stats(),
        }

    def adaptive_sleep_ms(self) -> int:
        if self._idle_count >= 3:
            self._sleep_ms = min(32000, self._sleep_ms * 2)
        else:
            self._sleep_ms = self._min_sleep_ms
        if self._idle_count >= 5:
            self._sleep_ms = min(64000, self._sleep_ms * 2)
            return self._sleep_ms
        return self._sleep_ms

    @property
    def is_stable(self) -> bool:
        history = self.evaluator._history
        if len(history) < 5:
            return False
        recent = [h["total"] for h in history[-5:]]
        return all(s >= 0.7 for s in recent) and np.std(recent) < 0.05
