# -*- coding: utf-8 -*-
"""四坐标色块实体类型定义"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class ColorBlockTypes:
    """四坐标色块: 位置 + 大小 + 颜色 + 运动/时间"""

    block_id: str = ""
    x: float = 0.5
    y: float = 0.5
    w: float = 0.05
    h: float = 0.05
    r: float = 0.5
    g: float = 0.5
    b: float = 0.5
    u: float = 0.0
    v: float = 0.0
    label: str = ""
    confidence: float = 0.5
    mass: float = 1.0
    elasticity: float = 0.8
    born_at: float = 0.0
    ttl: float = 999.0

    def to_9vec(self) -> np.ndarray:
        return np.array([self.x, self.y, self.w, self.h,
                         self.r, self.g, self.b, self.u, self.v],
                        dtype=np.float32)

    def to_4coord(self) -> np.ndarray:
        return np.array([self.x, self.y, self.w, self.h], dtype=np.float32)

    def center(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x - self.w/2, self.y - self.h/2,
                self.x + self.w/2, self.y + self.h/2)

    def speed(self) -> float:
        return float(np.sqrt(self.u**2 + self.v**2))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.block_id, "x": round(self.x, 4), "y": round(self.y, 4),
            "w": round(self.w, 4), "h": round(self.h, 4),
            "r": round(self.r, 3), "g": round(self.g, 3), "b": round(self.b, 3),
            "u": round(self.u, 4), "v": round(self.v, 4),
            "label": self.label, "conf": round(self.confidence, 3),
            "mass": round(self.mass, 3),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ColorBlock:
        return cls(
            block_id=d.get("id", ""), x=d.get("x", 0.5), y=d.get("y", 0.5),
            w=d.get("w", 0.05), h=d.get("h", 0.05),
            r=d.get("r", 0.5), g=d.get("g", 0.5), b=d.get("b", 0.5),
            u=d.get("u", 0.0), v=d.get("v", 0.0),
            label=d.get("label", ""), confidence=d.get("conf", 0.5),
            mass=d.get("mass", 1.0),
        )

    def overlaps(self, other: ColorBlock) -> float:
        x1, y1, x2, y2 = self.bbox()
        ox1, oy1, ox2, oy2 = other.bbox()
        ix = max(0.0, min(x2, ox2) - max(x1, ox1))
        iy = max(0.0, min(y2, oy2) - max(y1, oy1))
        inter = ix * iy
        self_area = self.w * self.h
        other_area = other.w * other.h
        total = self_area + other_area + 1e-10
        return inter / total

    def blend_with(self, other: ColorBlock, overlap_ratio: float):
        w = overlap_ratio * 0.5
        self.r = np.clip((1-w)*self.r + w*other.r, 0, 1)
        self.g = np.clip((1-w)*self.g + w*other.g, 0, 1)
        self.b = np.clip((1-w)*self.b + w*other.b, 0, 1)


# [修复 2026-08-17 代码内部死引用专项]
# 类 ColorBlockTypes 为 ColorBlock 改名后的实现；引用方（color.block.universe、
# vision.algorithms.block.guided.optical.flow 链）仍按旧名 ColorBlock 导入，补兼容别名。
ColorBlock = ColorBlockTypes
