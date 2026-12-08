"""决策类型定义 — L1 定义层版本"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass
class DecisionResult:
    decision_type: str
    decision_content: Dict[str, Any]
    action_plan: List[Any]
    fusion_info: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    confidence_scores: Optional[Dict[str, float]] = None
    timestamp: float = None
    # [P345] System One / System Two 区分
    # system_type: "one" = 快速直觉决策 (System 1)
    #              "two" = 慢速推理决策 (System 2)
    system_type: str = "two"

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
