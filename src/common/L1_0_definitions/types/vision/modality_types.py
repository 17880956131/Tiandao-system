# -*- coding: utf-8 -*-
"""视觉模态类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class VisualModality(Enum):
    RGB = "rgb"
    DEPTH = "depth"
    THERMAL = "thermal"
    LIDAR = "lidar"
    MULTI_VIEW = "multi_view"


class VisionMode(Enum):
    BASIC = "basic"
    ENHANCED = "enhanced"


__all__ = ["VisualModality", "VisionMode"]
