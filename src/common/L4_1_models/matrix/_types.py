# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class MatrixState:
    tensor: np.ndarray = None
    time_idx: int = 0
    wave_pattern: Optional[Dict[str, Any]] = None
    attention_weights: Optional[np.ndarray] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
