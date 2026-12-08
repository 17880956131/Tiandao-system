# -*- coding: utf-8 -*-
"""
块引导光流 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.vision.algorithms.block.guided.optical.flow。
本文件保留兼容入口：
  - SparseBlockFlowComputer / BlockGuidedOpticalFlow 已在 L4 继承 BaseModule，直接重导出
  - BlockSegmenter / AttentionWeighter / GuidedFilterInterpolator 补充 BaseModule 生命周期
  - ColorBlock 扩展 L4 版本，添加光流专用字段（importance, _prev_rgb, boundary_points）

整改记录：
  - 原实现与 common 版本 94.5% 重复（多加 BaseModule + 本地 ColorBlock 简化版）
  - 2026-07-09 改为薄壳继承包装，ColorBlock 改为扩展 L4 基类
  - 2026-10-08 P516 治理：core/ → algorithms/ 扁平化
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule
from common.L4_0_engines.vision.color_block.color.block.universe import (
    ColorBlock as _ColorBlockBase,
)
from common.L4_0_engines.vision.algorithms.block.guided.optical.flow import (
    AttentionWeighter as _AttentionWeighter,
    SparseBlockFlowComputer,
    GuidedFilterInterpolator as _GuidedFilterInterpolator,
    BlockGuidedOpticalFlow,
)

logger = logging.getLogger("BlockGuidedFlow")


@dataclass
class OpticalFlowColorBlock(_ColorBlockBase):
    """色块 — 继承 color_block_universe.ColorBlock，扩展光流专用字段"""
    importance: float = 0.5
    _prev_rgb: Optional[Tuple[float, float, float]] = None

    def boundary_points(self, img_h: int, img_w: int) -> np.ndarray:
        """返回色块4角 + 4边中点 = 8个关键点 (pixel坐标)"""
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


from common.L4_0_engines.vision.color_block.segmenter import BlockSegmenterL414


from common.L4_0_engines.vision.algorithms.block.guided.optical.flow import AttentionWeighter


from common.L4_0_engines.vision.algorithms.block.guided.optical.flow import GuidedFilterInterpolator


__all__ = [
    "AttentionWeighter",
    "SparseBlockFlowComputer",
    "GuidedFilterInterpolator",
    "BlockGuidedOpticalFlow",
]
