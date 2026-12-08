from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
"""
色块编码光流体世界模型 - 数据类型定义
"""

from enum import Enum
from dataclasses import dataclass
from typing import Tuple


from common.L1_0_definitions.types.shared_color_types import ColorSpace


@dataclass
class CornerColorBlock:
    """色块定义（角点坐标版）

    四维时空表示：
    - 空间：4个角点坐标 (x1,y1), (x2,y2), (x3,y3), (x4,y4)
    - 颜色：RGB/HSV/LAB 编码
    - 时间：时间戳
    - 运动：速度向量
    """
    # 4个角点坐标 - 按顺时针顺序：左上、右上、右下、左下
    corners: Tuple[Tuple[int, int], Tuple[int, int],
                   Tuple[int, int], Tuple[int, int]]

    # 颜色编码（同时作为位置属性的表达）
    color: Tuple[int, int, int]  # RGB 0-255
    color_space: ColorSpace = ColorSpace.RGB

    # 时间坐标
    timestamp: float = 0.0

    # 运动向量（速度）
    velocity: Tuple[float, float] = (0.0, 0.0)

    # 色块ID和标签
    block_id: str = ""
    label: str = "undefined"

    # 特征属性
    area: float = 0.0
    aspect_ratio: float = 1.0

    def __post_init__(self):
        """初始化后计算派生属性"""
        self._compute_derived_properties()

    def _compute_derived_properties(self):
        """计算面积和宽高比"""
        if self.corners and len(self.corners) >= 2:
            (x1, y1), (_, _), (x2, y2), (_, _) = self.corners
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            self.area = width * height
            self.aspect_ratio = width / height if height > 0 else 1.0

    def get_center(self) -> Tuple[float, float]:
        """获取中心点"""
        (x1, y1), _, (x3, y3), _ = self.corners
        return ((x1 + x3) / 2, (y1 + y3) / 2)


@dataclass
class ColorBlockMotion:
    """色块运动状态"""
    block_id: str
    timestamp: float
    position_delta: Tuple[float, float]  # 位置变化
    velocity: Tuple[float, float]        # 当前速度
    acceleration: Tuple[float, float]    # 加速度
    color_change: Tuple[float, float, float]  # 颜色变化
    confidence: 'Any' = None
    motion_vector: 'Any' = None


__all__ = ['ColorSpace', 'CornerColorBlock', 'ColorBlockMotion']


# 域前缀别名 — 消除与 vision/color/color_types 的命名歧义
WorldColorSpace = ColorSpace
WorldCornerColorBlock = CornerColorBlock
WorldColorBlockMotion = ColorBlockMotion
