# -*- coding: utf-8 -*-
"""色彩块类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


class BlockType:
    UNKNOWN = "unknown"
    SOLID = "solid"
    GRADIENT = "gradient"
    PATTERN = "pattern"


# 从共享类型导入，避免循环
from common.L1_0_definitions.types.shared_color_types import ColorSpace


from common.L1_0_definitions.types.world.model.color.block.types import CornerColorBlock


from common.L1_0_definitions.types.world.model.color.block.types import ColorBlockMotion


__all__ = [
    "BlockType",
    "ColorSpace",
    "CornerColorBlock",
    "ColorBlockMotion",
]


# 域前缀别名 — 消除与 world/model/color/block/types 的命名歧义
VisionColorSpace = ColorSpace
VisionCornerColorBlock = CornerColorBlock
VisionColorBlockMotion = ColorBlockMotion
