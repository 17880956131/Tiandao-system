# -*- coding: utf-8 -*-
"""天道进化引擎 — 信号提取器

Evolver Signals: extractSignals + mergeSignals
从运行时日志/性能数据/用户输入中提取进化信号, 驱动 Mutation 决策。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.evolution.evolution_signal_types import EvolutionSignal

from dataclasses import field
from typing import Any, Dict, List, Set


class SignalExtractor(BaseModule):
    """信号提取器 — Evolver signals.js

    从运行时日志/性能数据/用户输入中提取进化信号,
    驱动 Mutation 决策。
    """

    SIGNAL_PROFILES = {
        "painting_error": {"category": "error", "default_strength": 0.8},
        "convergence_stuck": {"category": "error", "default_strength": 0.7},
        "high_entropy": {"category": "error", "default_strength": 0.6},
        "safety_violation": {"category": "error", "default_strength": 0.95},
        "stable_success_plateau": {"category": "success", "default_strength": 0.5},
        "convergence_reached": {"category": "success", "default_strength": 0.9},
        "user_feature_request": {"category": "user", "default_strength": 0.7},
        "user_improvement_suggestion": {"category": "user", "default_strength": 0.6},
        "perf_bottleneck": {"category": "system", "default_strength": 0.6},
        "evolution_saturation": {"category": "saturation", "default_strength": 0.5},
        "capability_gap": {"category": "system", "default_strength": 0.7},
        "idle_window": {"category": "system", "default_strength": 0.3},
    }

    def __init__(self):
        self._signal_history: List[EvolutionSignal] = []
        self._max_history = 50

    def extract(self, metrics: Dict[str, Any]) -> List[EvolutionSignal]:
        signals = []

        if metrics.get("error_count", 0) > 0:
            signals.append(EvolutionSignal(
                key="painting_error", category="error",
                strength=min(1.0, 0.3 + metrics["error_count"] * 0.2),
                source="runtime", metadata={"count": metrics["error_count"]}
            ))

        if metrics.get("stagnation", 0) > 3:
            signals.append(EvolutionSignal(
                key="convergence_stuck", category="error",
                strength=min(1.0, metrics["stagnation"] * 0.15),
                source="convergence_monitor"
            ))

        if metrics.get("entropy", 0) > 0.6:
            signals.append(EvolutionSignal(
                key="high_entropy", category="error",
                strength=metrics["entropy"] * 1.2,
                source="cognitive_state"
            ))

        if (metrics.get("stable_success", 0) >= 5 and
                metrics.get("gap_trend", 0) > -0.01):
            signals.append(EvolutionSignal(
                key="stable_success_plateau", category="success",
                strength=0.5 + min(0.5, metrics["stable_success"] * 0.05),
                source="convergence_monitor"
            ))

        if metrics.get("converged", False):
            signals.append(EvolutionSignal(
                key="convergence_reached", category="success",
                strength=0.9, source="convergence_monitor"
            ))

        if metrics.get("saturation", 0) > 1:
            signals.append(EvolutionSignal(
                key="evolution_saturation", category="saturation",
                strength=min(1.0, metrics["saturation"] * 0.3),
                source="evolution_engine"
            ))

        self._signal_history.extend(signals)
        if len(self._signal_history) > self._max_history:
            self._signal_history = self._signal_history[-self._max_history:]

        return signals

    def get_signal_keys(self) -> Set[str]:
        return set(s.key for s in self._signal_history[-20:])

    @property
    def recent_signals(self) -> List[EvolutionSignal]:
        return self._signal_history[-10:]
