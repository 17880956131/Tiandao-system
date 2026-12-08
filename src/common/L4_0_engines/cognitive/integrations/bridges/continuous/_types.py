# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class ContinuousInjectionResult:
    source: str = "language_plugin"
    state_norm: float = 0.0
    energy_delta: float = 0.0
    coherence_after: float = 0.0
    resonance_strength: float = 0.0
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
