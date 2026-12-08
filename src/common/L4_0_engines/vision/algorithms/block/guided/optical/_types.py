# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from common.L4_0_engines.vision.color_block.color.block.universe import ColorBlock as _ColorBlockBase


# [修复 2026-08-17 代码内部死引用专项]
# 引用方 flow.py 按 `from ._types import ColorBlock` 导入，补兼容导出。
ColorBlock = _ColorBlockBase


@dataclass
class OpticalFlowBlockTypes(_ColorBlockBase):
    importance: float = 0.5
    _prev_rgb: Optional[Tuple[float, float, float]] = None

    def boundary_points(self, img_h: int, img_w: int) -> np.ndarray:
        cx_px = int(self.x * img_w)
        cy_px = int(self.y * img_h)
        hw = int(self.w * img_w / 2)
        hh = int(self.h * img_h / 2)
        pts = np.array([
            [cx_px - hw, cy_px - hh],
            [cx_px,      cy_px - hh],
            [cx_px + hw, cy_px - hh],
            [cx_px + hw, cy_px       ],
            [cx_px + hw, cy_px + hh],
            [cx_px,      cy_px + hh],
            [cx_px - hw, cy_px + hh],
            [cx_px - hw, cy_px       ],
        ], dtype=np.float32)
        pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)
        return pts
