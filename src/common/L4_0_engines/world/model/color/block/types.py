"""色彩块类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.vision.color.color_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.vision.color.color_types import (
    BlockType,
    ColorSpace,
    CornerColorBlock,
    ColorBlockMotion,
)

__all__ = [
    "BlockType",
    "ColorSpace",
    "CornerColorBlock",
    "ColorBlockMotion",
]
