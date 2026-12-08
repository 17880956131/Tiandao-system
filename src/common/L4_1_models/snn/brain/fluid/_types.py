# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any

import numpy as np


@dataclass
class BrainFluidTick:
    tick_id: int
    timestamp: float

    freq_input: np.ndarray
    encoder_spikes: np.ndarray
    encoder_membrane: np.ndarray

    liquid_state: Dict[str, Any]

    decoder_spikes: np.ndarray
    decoder_firing_rate: np.ndarray

    cognitive_delta: np.ndarray
    lateral_mean: float
    total_energy: float

    spike_count_total: int
    active_entities: int

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tick_id": self.tick_id, "timestamp": self.timestamp,
            "freq_mean": float(np.mean(np.abs(self.freq_input))),
            "encoder_spike_mean": float(np.mean(self.encoder_spikes)),
            "decoder_spike_mean": float(np.mean(self.decoder_spikes)),
            "decoder_firing_rate_mean": float(np.mean(self.decoder_firing_rate)),
            "cognitive_delta_mean": float(np.mean(np.abs(self.cognitive_delta))),
            "lateral_mean": self.lateral_mean,
            "total_energy": self.total_energy,
            "liquid_v_mean": self.liquid_state.get("V_mean", 0.0),
            "spike_count_total": self.spike_count_total,
            "active_entities": self.active_entities,
        }


@dataclass
class DualPulseTick:
    tick_id: int
    timestamp: float

    sensory_input: np.ndarray
    snn1_spikes: np.ndarray
    upper_cognitive_state: np.ndarray
    liquid_state: Dict[str, Any]
    lower_cognitive_state: np.ndarray
    snn3_spikes: np.ndarray
    output_action: np.ndarray

    feedback: Dict[str, Any]

    total_spikes: int
    energy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tick_id": self.tick_id, "timestamp": self.timestamp,
            "snn1_spike_count": int(np.sum(self.snn1_spikes)),
            "snn3_spike_count": int(np.sum(self.snn3_spikes)),
            "total_spikes": self.total_spikes,
            "energy": self.energy,
            "action_norm": float(np.linalg.norm(self.output_action)),
            "feedback_coherence": self.feedback.get("coherence", 0.0),
            "feedback_modulation": self.feedback.get("modulation", 0.0),
            "liquid_v_mean": self.liquid_state["membrane"]["V_mean"]
            if isinstance(self.liquid_state, dict) else 0.0,
        }
