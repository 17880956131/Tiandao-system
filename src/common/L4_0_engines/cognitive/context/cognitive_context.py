# -*- coding: utf-8 -*-

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class CognitiveContext:
    state_vector: np.ndarray = field(
        default_factory=lambda: np.zeros(64, dtype=np.float32))
    memory_state: Dict[str, Any] = field(default_factory=dict)
    attention_weights: np.ndarray = field(
        default_factory=lambda: np.zeros(16, dtype=np.float32))
    energy_level: float = 0.7
    entropy: float = 0.3
    coherence: float = 0.5
    focus_depth: int = 3
    perception_inputs: Dict[str, np.ndarray] = field(default_factory=dict)
    meta_flags: Dict[str, bool] = field(default_factory=dict)
    runtime_stats: Dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_vector_shape": self.state_vector.shape,
            "memory_keys": list(self.memory_state.keys()),
            "attention_mean": float(np.mean(self.attention_weights)),
            "energy_level": self.energy_level,
            "entropy": self.entropy,
            "coherence": self.coherence,
            "focus_depth": self.focus_depth,
            "perception_modalities": list(self.perception_inputs.keys()),
            "meta_flags": self.meta_flags,
            "runtime_stats": self.runtime_stats,
            "timestamp": self.timestamp,
        }

    def update_from_signal(self, signal: Dict[str, float]):
        for key in ("energy_level", "entropy", "coherence"):
            if key in signal:
                setattr(self, key, float(signal[key]))

    def get_urgency(self) -> float:
        return 1.0 - self.energy_level * 0.6 - self.coherence * 0.4

    def get_complexity(self) -> float:
        n_modalities = max(len(self.perception_inputs), 1)
        return min(
            1.0,
            self.entropy * 0.5
            + np.log2(n_modalities) * 0.3
            + self.get_urgency() * 0.2,
        )
