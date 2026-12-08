# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ColorBlockState:
    """单个色块的 4 坐标 + 完整 RGB 状态"""

    cx: float = 0.5
    cy: float = 0.5
    u: float = 0.0
    v: float = 0.0
    r: float = 0.5
    g: float = 0.5
    b: float = 0.5
    alpha: float = 1.0
    idx: int = 0

    def to_4coord(self) -> np.ndarray:
        """用户概念: 4坐标 = (x, y, c1, c2)"""
        return np.array([self.cx, self.cy, self.r, self.g], dtype=np.float32)

    def to_8vec(self) -> np.ndarray:
        """完整 8 维状态向量"""
        return np.array([self.cx, self.cy, self.u, self.v,
                         self.r, self.g, self.b, self.alpha], dtype=np.float32)

    def to_rgb(self) -> Tuple[float, float, float]:
        return (self.r, self.g, self.b)

    def to_gray(self) -> float:
        return 0.299 * self.r + 0.587 * self.g + 0.114 * self.b

    def clone(self) -> "ColorBlockState":
        return ColorBlockState(
            cx=self.cx, cy=self.cy, u=self.u, v=self.v,
            r=self.r, g=self.g, b=self.b, alpha=self.alpha, idx=self.idx,
        )


@dataclass
class EvolutionConfig:
    """颜色动力学演化参数"""

    dt: float = 0.05
    diffusion_rate: float = 0.02
    decay_rate: float = 0.005
    oscillate_amplitude: float = 0.3
    oscillate_frequency: float = 2.0
    advection_enabled: bool = True
    diffusion_enabled: bool = True
    decay_enabled: bool = False
    oscillate_enabled: bool = False
    clip_colors: bool = True
