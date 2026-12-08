# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class ContinuousReasoningResult:
    state_trajectory: np.ndarray
    final_state: np.ndarray
    energy: float
    convergence_steps: int
    text_output: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
