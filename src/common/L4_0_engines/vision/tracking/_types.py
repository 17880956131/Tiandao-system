# -*- coding: utf-8 -*-
"""
人脸分析器类型定义
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class FaceResult:
    found: bool = False
    landmarks: Optional[np.ndarray] = None
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    head_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    expression: str = "neutral"
    expression_probs: Dict[str, float] = field(default_factory=dict)
    ear_left: float = 0.0
    ear_right: float = 0.0
    mar: float = 0.0
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "found": self.found,
            "bbox": self.bbox,
            "head_pose": {
                "pitch": round(self.head_pose[0], 2),
                "yaw": round(self.head_pose[1], 2),
                "roll": round(self.head_pose[2], 2),
            },
            "expression": self.expression,
            "ear_left": round(self.ear_left, 4),
            "ear_right": round(self.ear_right, 4),
            "mar": round(self.mar, 4),
            "duration_ms": round(self.duration_ms, 1),
        }
