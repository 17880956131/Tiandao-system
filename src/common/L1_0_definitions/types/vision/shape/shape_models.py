# -*- coding: utf-8 -*-
"""形状识别数据模型 — L1 定义层版本

分层色块形状识别的数据结构和枚举类型
"""
from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import Tuple, Optional, List, Dict
import numpy as np


class LayerType(Enum):
    """图层类型"""
    BACKGROUND = "background"
    MIDDLE = "middle"
    FOREGROUND = "foreground"
    OVERLAY = "overlay"


class ShapeCategory(Enum):
    """形状类别"""
    UNKNOWN = "unknown"
    CIRCLE = "circle"
    RECTANGLE = "rectangle"
    TRIANGLE = "triangle"
    POLYGON = "polygon"
    CHARACTER = "character"
    OBJECT = "object"
    SCENERY = "scenery"


@dataclass
class LayerBlock:
    """图层色块"""
    corners: Tuple[Tuple[int, int], Tuple[int, int],
                   Tuple[int, int], Tuple[int, int]]
    color: Tuple[int, int, int]
    layer_type: LayerType
    block_id: str
    z_index: int = 0

    def get_center(self) -> Tuple[float, float]:
        """获取中心点"""
        (x1, y1), _, (x3, y3), _ = self.corners
        return ((x1 + x3) / 2, (y1 + y3) / 2)

    def get_area(self) -> float:
        """获取面积"""
        (x1, y1), (x2, _), _, (_, y4) = self.corners
        return (x2 - x1) * (y4 - y1)


@dataclass
class Shape:
    """形状定义"""
    shape_id: str
    category: ShapeCategory
    blocks: List[LayerBlock]
    bounding_box: Tuple[int, int, int, int]
    contour: Optional[np.ndarray] = None
    centroid: Optional[Tuple[float, float]] = None
    confidence: float = 1.0
    label: str = ""

    def get_center(self) -> Tuple[float, float]:
        """获取形状中心"""
        if self.centroid:
            return self.centroid
        x1, y1, x2, y2 = self.bounding_box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def get_area(self) -> float:
        """获取形状面积"""
        x1, y1, x2, y2 = self.bounding_box
        return (x2 - x1) * (y2 - y1)


@dataclass
class LayeredImage:
    """分层图像"""
    layers: Dict[LayerType, List[LayerBlock]]
    width: int
    height: int
    shapes: List[Shape] = field(default_factory=list)


__all__ = [
    "LayerType",
    "ShapeCategory",
    "LayerBlock",
    "Shape",
    "LayeredImage",
]
