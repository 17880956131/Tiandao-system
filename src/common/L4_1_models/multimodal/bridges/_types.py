# -*- coding: utf-8 -*-
from enum import Enum
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, field


class ControlType(Enum):
    """PP-VCtrl 控制类型"""
    CANNY = "canny"
    MASK = "mask"
    POSE = "pose"
    DEPTH = "depth"
    HYBRID = "hybrid"


@dataclass
class ControlSignal:
    """控制信号数据"""
    control_type: ControlType
    frames: np.ndarray
    strength: float = 1.0
    reference_frame: Optional[np.ndarray] = None
    metadata: Dict = field(default_factory=dict)
