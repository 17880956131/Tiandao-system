"""马尔可夫状态类型定义 — L1 定义层版本"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass
class StateSignature:
    state_id: int
    attention_vector: Any
    energy_spectrum: Optional[Any]
    confidence: float
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "state_id": self.state_id,
            "attention_dim": self.attention_vector.shape[0]
            if hasattr(self.attention_vector, "shape") else 0,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
        }
