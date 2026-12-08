
from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.desktop.task_builder.ponytail.filter import (
    PonytailIntensity,
    TiangongPonytailFilter,
)

logger = logging.getLogger(__name__)


@dataclass
class OptimizationMetrics:
    token_reduction_pct: float = 0.0
    line_reduction_pct: float = 0.0
    task_success: bool = False
    error_count: int = 0
    generation_ms: float = 0.0
    task_complexity: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "tokens": round(self.token_reduction_pct * 100, 1),
            "lines": round(self.line_reduction_pct * 100, 1),
            "success": self.task_success,
            "errors": self.error_count,
            "ms": round(self.generation_ms, 1),
            "complexity": round(self.task_complexity, 2),
        }


@dataclass
class RungWeightEvolution:
    rung: int = 0
    rung_name: str = ""
    weight: float = 1.0
    initial_weight: float = 1.0
    success_boost: float = 0.0
    error_penalty: float = 0.0
    usage_count: int = 0
    avg_token_savings: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "rung": self.rung, "name": self.rung_name,
            "weight": round(self.weight, 4),
            "initial": round(self.initial_weight, 4),
            "boost": round(self.success_boost, 3),
            "penalty": round(self.error_penalty, 3),
            "usage": self.usage_count,
            "avg_savings": round(self.avg_token_savings, 1),
        }


from common.L4_0_engines.evolution.recursive.evolution.governor import EvolutionCycle


class PonytailEvolutionaryOptimizer(BaseModule):

    DEFAULT_RUNG_WEIGHTS: Dict[int, float] = {
        0: 0.2,   # YAGNI: low weight by default, cautious about deleting
        1: 0.5,   # Stdlib: moderate weight
        2: 0.6,   # Native: moderate-high
        3: 0.5,   # Dependency: moderate
        4: 0.8,   # One-line: high weight
        5: 0.4,   # Minimum: baseline
    }

    RUNG_NAMES: Dict[int, str] = {
        0: "YAGNI", 1: "Stdlib", 2: "Native",
        3: "Dependency", 4: "OneLine", 5: "Minimum",
    }

    def __init__(self, ponytail_filter: Any = None,
                   learning_rate: float = 0.05,
                   cycle_size: int = 10,
                   min_success_rate: float = 0.80,
                   max_intensity_steps: int = 3):
        self._filter = ponytail_filter
        self.learning_rate = learning_rate
        self.cycle_size = cycle_size
        self.min_success_rate = min_success_rate
        self.max_intensity_steps = max_intensity_steps

        self._rung_weights = dict(self.DEFAULT_RUNG_WEIGHTS)
        self._initial_weights = dict(self.DEFAULT_RUNG_WEIGHTS)
        self._metrics_history: List[OptimizationMetrics] = []
        self._evolution_cycles: List[EvolutionCycle] = []
        self._cycle_counter = 0
        self._current_intensity = "full"
        self._intensity_step = 0

        if self._filter is None:
            self._filter = TiangongPonytailFilter()
        self._PonytailIntensity = PonytailIntensity

    def ingest_feedback(self, metrics: OptimizationMetrics):
        self._metrics_history.append(metrics)

        for rung in range(6):
            rung_weight = self._rung_weights.get(rung, 0.5)

            if metrics.task_success:
                rung_weight += self.learning_rate * min(
                    1.0, (metrics.token_reduction_pct + metrics.line_reduction_pct) / 2,
                )
            else:
                rung_weight -= self.learning_rate * 0.5

            rung_weight = max(0.05, min(1.5, rung_weight))
            self._rung_weights[rung] = rung_weight

        if len(self._metrics_history) >= self.cycle_size:
            self._evolve_cycle()

    def _evolve_cycle(self):
        self._cycle_counter += 1
        recent = self._metrics_history[-self.cycle_size:]

        success_rate = sum(1 for m in recent if m.task_success) / max(len(recent), 1)
        avg_token = np.mean([m.token_reduction_pct for m in recent]) if recent else 0
        avg_line = np.mean([m.line_reduction_pct for m in recent]) if recent else 0

        old_intensity = self._current_intensity

        if success_rate >= self.min_success_rate:
            if self._intensity_step < self.max_intensity_steps:
                self._intensity_step += 1
            intensity_sequence = ["lite", "full", "ultra"]
            idx = min(self._intensity_step, len(intensity_sequence) - 1)
            self._current_intensity = intensity_sequence[idx]
        else:
            self._intensity_step = max(0, self._intensity_step - 1)
            intensity_sequence = ["lite", "full", "ultra"]
            idx = max(0, min(self._intensity_step, len(intensity_sequence) - 1))
            self._current_intensity = intensity_sequence[idx]

            for rung in range(3):
                self._rung_weights[rung] = max(0.1, self._rung_weights.get(rung, 0.5) - 0.05)

        if self._filter:
            intensity_map = {
                "off": self._PonytailIntensity.OFF,
                "lite": self._PonytailIntensity.LITE,
                "full": self._PonytailIntensity.FULL,
                "ultra": self._PonytailIntensity.ULTRA,
            }
            self._filter.default_intensity = intensity_map.get(
                self._current_intensity, self._PonytailIntensity.FULL,
            )

        cycle = EvolutionCycle(
            cycle_id=self._cycle_counter,
            tasks_processed=len(recent),
            success_rate=success_rate,
            avg_token_reduction=avg_token * 100,
            avg_line_reduction=avg_line * 100,
            intensity_before=old_intensity,
            intensity_after=self._current_intensity,
            rung_weights=dict(self._rung_weights),
            timestamp=time.time(),
        )
        self._evolution_cycles.append(cycle)

        self._metrics_history = self._metrics_history[-self.cycle_size * 10:]

    def get_rung_weights(self) -> Dict[int, RungWeightEvolution]:
        result: Dict[int, RungWeightEvolution] = {}
        for rung in range(6):
            result[rung] = RungWeightEvolution(
                rung=rung,
                rung_name=self.RUNG_NAMES.get(rung, f"Rung{rung}"),
                weight=self._rung_weights.get(rung, 0.5),
                initial_weight=self._initial_weights.get(rung, 0.5),
                success_boost=0.0,
                error_penalty=0.0,
                usage_count=0,
            )
        return result

    def recommend_intensity(self) -> str:
        if not self._evolution_cycles:
            return self._current_intensity

        recent_cycles = self._evolution_cycles[-3:]
        avg_success = np.mean([c.success_rate for c in recent_cycles])

        if avg_success >= 0.95:
            return "ultra"
        if avg_success >= self.min_success_rate:
            return "full"
        return "lite"

    def reset(self):
        self._rung_weights = dict(self.DEFAULT_RUNG_WEIGHTS)
        self._initial_weights = dict(self.DEFAULT_RUNG_WEIGHTS)
        self._metrics_history = []
        self._evolution_cycles = []
        self._cycle_counter = 0
        self._current_intensity = "full"
        self._intensity_step = 0

    def get_evolution_report(self) -> Dict[str, Any]:
        return {
            "cycle_count": self._cycle_counter,
            "current_intensity": self._current_intensity,
            "recommended_intensity": self.recommend_intensity(),
            "learning_rate": self.learning_rate,
            "cycle_size": self.cycle_size,
            "min_success_rate": self.min_success_rate,
            "rung_weights": {
                str(k): {
                    "name": v.rung_name,
                    "weight": round(v.weight, 4),
                    "initial": round(v.initial_weight, 4),
                    "delta": round(v.weight - v.initial_weight, 4),
                }
                for k, v in self.get_rung_weights().items()
            },
            "cycles": [
                c.to_dict() for c in self._evolution_cycles[-10:]
            ],
            "total_tasks_tracked": (
                len(self._metrics_history) +
                sum(c.tasks_processed for c in self._evolution_cycles)
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_evolution_report()


__all__ = [
    "PonytailEvolutionaryOptimizer",
    "OptimizationMetrics",
    "RungWeightEvolution",
    "EvolutionCycle",
]
