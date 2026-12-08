# -*- coding: utf-8 -*-
"""注意力流数据模型 — L1 定义层版本

光流注意力整合的数据结构和枚举类型
"""
from __future__ import annotations

from enum import Enum
from dataclasses import dataclass
from typing import Tuple, List, Dict, Any
import numpy as np


class MotionPattern(Enum):
    """运动模式分类"""
    STATIC = "static"
    TRANSLATION = "translation"
    ROTATION = "rotation"
    SCALE = "scale"
    COMPLEX = "complex"


class AttentionLevel(Enum):
    """注意力级别"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class AttentionBlock:
    """注意力色块"""
    corners: Tuple[Tuple[int, int], Tuple[int, int],
                   Tuple[int, int], Tuple[int, int]]
    color: Tuple[int, int, int]
    block_id: str
    attention_level: AttentionLevel
    motion_pattern: MotionPattern
    motion_vector: Tuple[float, float]
    confidence: float = 1.0
    weight: float = 1.0

    def get_center(self) -> Tuple[float, float]:
        """获取中心点"""
        (x1, y1), _, (x3, y3), _ = self.corners
        return ((x1 + x3) / 2, (y1 + y3) / 2)


@dataclass
class AttentionFlowResult:
    """注意力光流结果"""
    flow_field: np.ndarray
    attention_blocks: List[AttentionBlock]
    focused_flow: np.ndarray
    motion_summary: Dict[str, Any]
    processing_time: float


__all__ = [
    "MotionPattern",
    "AttentionLevel",
    "AttentionBlock",
    "AttentionFlowResult",
]
