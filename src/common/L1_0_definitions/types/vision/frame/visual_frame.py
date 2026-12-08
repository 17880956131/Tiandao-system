# -*- coding: utf-8 -*-
"""视觉引擎数据模型 — L1 定义层版本

实时视觉推理的数据结构和枚举类型
"""
from __future__ import annotations

from enum import Enum
from dataclasses import dataclass
from typing import Tuple, Optional, Dict
import numpy as np


class RenderMode(Enum):
    """渲染模式"""
    DIRECT_PREDICTION = "direct"
    WARP_AND_REFINE = "warp"
    NEURAL_BLEND = "blend"
    HYBRID = "hybrid"


class QualityLevel(Enum):
    """质量等级"""
    FAST = "fast"
    BALANCED = "balanced"
    HIGH = "high"


@dataclass
class VisualFrame:
    """视觉帧数据"""
    image: np.ndarray
    timestamp: float
    flow: Optional[np.ndarray] = None
    features: Optional[Dict] = None
    confidence: float = 1.0


from common.L2_0_tools.inference._types import InferenceResult


__all__ = [
    "RenderMode",
    "QualityLevel",
    "VisualFrame",
    "InferenceResult",
]
