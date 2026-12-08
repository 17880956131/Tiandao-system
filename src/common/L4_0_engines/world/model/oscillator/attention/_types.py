# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OscillatorConfig:
    feature_dim: int = 64
    grid_size: int = 8
    coupling_strength: float = 0.5
    evolution_steps: int = 3
    flow_influence: float = 0.3
    threshold: float = 0.1
    use_amplitude_gate: bool = True
