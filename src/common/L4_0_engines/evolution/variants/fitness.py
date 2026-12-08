# -*- coding: utf-8 -*-
"""天道进化引擎 — 多维适应度评估器

Evolver outcome.score + Tiandao TripleEvaluator

评分维度:
  1. convergence_score: 收敛距离 (越近越好, 0=gaps→0)
  2. stability_score: 稳定性 (波动越小越好)
  3. efficiency_score: 效率 (迭代次数越少越好)
  4. innovation_score: 创新度 (突破幅度越大越好)
  5. safety_score: 安全合规 (violation=0)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
from typing import Any, Dict, List


class MultiFitnessEvaluator(BaseModule):
    """多维适应度评估 — Evolver outcome.score + Tiandao TripleEvaluator"""

    def __init__(self):
        self._history: List[Dict] = []

    def evaluate(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        gap = metrics.get("gap", 0.5)
        energy = metrics.get("energy", 0.5)
        attention = metrics.get("attention", 0.5)
        entropy = metrics.get("entropy", 0.3)
        iterations = metrics.get("iterations", 0)
        safety_violations = metrics.get("safety_violations", 0)
        stagnation = metrics.get("stagnation", 0)

        convergence = max(0.0, 1.0 - gap)
        stability = 1.0 - min(1.0, stagnation * 0.2)
        efficiency = 1.0 - min(1.0, max(0, iterations - 5) * 0.02)
        innovation = energy * 0.4 + attention * 0.3 + (1.0 - entropy) * 0.3
        safety = 1.0 if safety_violations == 0 else max(0.0, 1.0 - safety_violations * 0.3)

        weights = {
            "convergence": 0.30,
            "stability": 0.20,
            "efficiency": 0.15,
            "innovation": 0.20,
            "safety": 0.15,
        }
        total = (
            weights["convergence"] * convergence +
            weights["stability"] * stability +
            weights["efficiency"] * efficiency +
            weights["innovation"] * innovation +
            weights["safety"] * safety
        )

        result = {
            "total": round(total, 4),
            "convergence": round(convergence, 4),
            "stability": round(stability, 4),
            "efficiency": round(efficiency, 4),
            "innovation": round(innovation, 4),
            "safety": round(safety, 4),
            "trend": metrics.get("gap_trend", 0),
        }
        self._history.append({**result, "time": time.time()})
        if len(self._history) > 100:
            self._history.pop(0)
        return result

    @property
    def best_score(self) -> float:
        if not self._history:
            return 0.0
        return max(h["total"] for h in self._history)

    @property
    def improvement_trend(self) -> float:
        if len(self._history) < 5:
            return 0.0
        recent = [h["total"] for h in self._history[-5:]]
        return (recent[-1] - recent[0]) / max(0.001, abs(recent[0]))
