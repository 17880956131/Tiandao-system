# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any

from dataclasses import dataclass
from typing import Dict, Any, List

import numpy as np


@dataclass
class SpikeTrain:
    data: np.ndarray
    time_steps: int
    neuron_count: int
    encoding_method: str
    source: str

    @property
    def spike_count(self) -> int:
        return int(np.sum(self.data))

    @property
    def mean_rate(self) -> float:
        return float(np.mean(self.data))


@dataclass
class SynapticCurrent:
    values: np.ndarray
    time_steps: int
    channel_count: int
    peak_amplitude: float
    decay_tau: float

    def to_tensor(self) -> np.ndarray:
        return self.values


@dataclass
class VisualCognitiveState:
    awareness: float
    attention: float
    energy: float
    coherence: float
    active_entities: List[str]
    entity_similarities: Dict[str, float]
    spike_count: int
    current_peak: float
    timestamp: float
    attention_focus: 'Any' = None
    detections_raw: 'Any' = None
    dominant_categories: 'Any' = None
    entity_count: 'Any' = None
    awareness_vector: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "awareness": round(self.awareness, 4),
            "attention": round(self.attention, 4),
            "energy": round(self.energy, 4),
            "coherence": round(self.coherence, 4),
            "active_entities": self.active_entities[:5],
            "top_similarity": max(self.entity_similarities.values()) if self.entity_similarities else 0,
            "spike_count": self.spike_count,
            "current_peak": round(self.current_peak, 4),
            "timestamp": self.timestamp,
        }
