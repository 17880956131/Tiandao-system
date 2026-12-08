# -*- coding: utf-8 -*-
"""时空认知轴类型定义"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class TimeSlot:
    tick: int = 0
    timestamp: float = field(default_factory=time.time)
    state_vector: Optional[np.ndarray] = None
    label: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def age_ticks(self, current_tick: int) -> int:
        return max(0, current_tick - self.tick)


@dataclass
class EpisodicRecord:
    tick: int
    timestamp: float = field(default_factory=time.time)
    location: Optional[Tuple[float, float]] = None
    state_vector: Optional[np.ndarray] = None
    event_summary: str = ""
    event_type: str = ""
    energy: float = 0.0
    attention_focus: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def vector_norm(self) -> float:
        if self.state_vector is None:
            return 0.0
        return float(np.linalg.norm(self.state_vector))
