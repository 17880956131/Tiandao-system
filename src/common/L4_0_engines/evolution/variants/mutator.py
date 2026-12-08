# -*- coding: utf-8 -*-
"""天道进化引擎 — 自适应变异器

Evolver buildMutation: 意图驱动突变

变异决策逻辑:
  1. 错误信号 → repair
  2. 稳定平台期 + drift → innovate
  3. 用户请求 → innovate
  4. 高风险时 → 降级为 optimize
  5. 闲置 → explore

Tiandao 对应:
  - meta_learning_modulator._update_modulated_hyperparams
  - cognitive_state_optimizer._apply_natural_gradient
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Any, Dict, List

from common.L1_0_definitions.types.evolution_types import (
    MutationCategory, StrategyMode, EvolutionPhase,
)
from .signals import EvolutionSignal


class AdaptiveMutator(BaseModule):
    """自适应变异器 — Evolver mutation.js"""

    STRATEGY_WEIGHTS = {
        StrategyMode.BALANCED:    {MutationCategory.REPAIR: 0.20, MutationCategory.OPTIMIZE: 0.30, MutationCategory.INNOVATE: 0.50},
        StrategyMode.INNOVATE:    {MutationCategory.REPAIR: 0.05, MutationCategory.OPTIMIZE: 0.15, MutationCategory.INNOVATE: 0.80},
        StrategyMode.HARDEN:      {MutationCategory.REPAIR: 0.40, MutationCategory.OPTIMIZE: 0.40, MutationCategory.INNOVATE: 0.20},
        StrategyMode.REPAIR_ONLY: {MutationCategory.REPAIR: 0.80, MutationCategory.OPTIMIZE: 0.20},
        StrategyMode.EXPLORE:     {MutationCategory.EXPLORE: 1.00},
    }

    PHASE_STRATEGY = {
        EvolutionPhase.EXPLORATION:   StrategyMode.INNOVATE,
        EvolutionPhase.CONVERGENCE:   StrategyMode.BALANCED,
        EvolutionPhase.CONSOLIDATION: StrategyMode.HARDEN,
        EvolutionPhase.TRANSFER:      StrategyMode.REPAIR_ONLY,
    }

    PHASE_MUTATION_RATES = {
        EvolutionPhase.EXPLORATION:   0.20,
        EvolutionPhase.CONVERGENCE:   0.10,
        EvolutionPhase.CONSOLIDATION: 0.05,
        EvolutionPhase.TRANSFER:      0.12,
    }

    def __init__(self, strategy: StrategyMode = StrategyMode.BALANCED):
        self.strategy = strategy
        self.phase = EvolutionPhase.EXPLORATION
        self._repair_loop_count = 0
        self._repair_loop_threshold = 3
        self._force_innovate = False
        self._cautious_execution = False

    def decide_category(self, signals: List[EvolutionSignal],
                        metrics: Dict[str, Any]) -> MutationCategory:
        signal_keys = set(s.key for s in signals)

        error_signals = [s for s in signals if s.category == "error"]
        if error_signals:
            strongest = max(error_signals, key=lambda s: s.strength)
            if strongest.strength >= 0.5:
                self._repair_loop_count += 1
                if self._repair_loop_count >= self._repair_loop_threshold:
                    self._force_innovate = True
                    self._repair_loop_count = 0
                    return MutationCategory.INNOVATE
                return MutationCategory.REPAIR

        self._repair_loop_count = 0
        self._force_innovate = False

        if "evolution_saturation" in signal_keys:
            return MutationCategory.EXPLORE

        if "stable_success_plateau" in signal_keys:
            entropy = metrics.get("entropy", 0.5)
            if entropy < 0.4:
                return MutationCategory.INNOVATE
            return MutationCategory.OPTIMIZE

        if "user_feature_request" in signal_keys:
            return MutationCategory.INNOVATE

        if "perf_bottleneck" in signal_keys:
            return MutationCategory.OPTIMIZE

        if "idle_window" in signal_keys:
            return MutationCategory.EXPLORE

        weights = self.STRATEGY_WEIGHTS.get(self.strategy, {})
        if not weights:
            return MutationCategory.OPTIMIZE
        categories = list(weights.keys())
        probs = [weights[c] for c in categories]
        probs = [p / sum(probs) for p in probs]
        idx = np.random.choice(len(categories), p=probs)
        return categories[idx]

    def compute_mutation_rate(self, gradient_norm: float = 0.5) -> float:
        base_rate = self.PHASE_MUTATION_RATES.get(self.phase, 0.10)
        rate = base_rate * (1.0 + gradient_norm * 0.5)
        if self._cautious_execution:
            rate *= 0.5
        return min(0.50, max(0.01, rate))

    def compute_crossover_rate(self) -> float:
        base = 0.7
        if self.phase == EvolutionPhase.EXPLORATION:
            base = 0.8
        elif self.phase == EvolutionPhase.CONSOLIDATION:
            base = 0.5
        return base

    def compute_elite_ratio(self) -> float:
        base = 0.15
        if self.phase == EvolutionPhase.CONSOLIDATION:
            base = 0.30
        elif self.phase == EvolutionPhase.TRANSFER:
            base = 0.10
        return base

    def update_phase(self, metrics: Dict[str, Any]):
        gap = metrics.get("gap", 1.0)
        energy = metrics.get("energy", 0.5)
        if gap > 0.5:
            self.phase = EvolutionPhase.EXPLORATION
        elif gap > 0.2:
            self.phase = EvolutionPhase.CONVERGENCE
        elif energy > 0.5:
            self.phase = EvolutionPhase.CONSOLIDATION
        else:
            self.phase = EvolutionPhase.TRANSFER
        self._cautious_execution = (metrics.get("consecutive_failures", 0) >= 2)

    @property
    def strategy_params(self) -> Dict[str, Any]:
        return {
            "phase": self.phase.value,
            "strategy": self.strategy.value,
            "mutation_rate": self.compute_mutation_rate(),
            "crossover_rate": self.compute_crossover_rate(),
            "elite_ratio": self.compute_elite_ratio(),
            "force_innovate": self._force_innovate,
            "cautious_execution": self._cautious_execution,
        }
