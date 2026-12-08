# -*- coding: utf-8 -*-
"""形状识别数据模型 — re-export 桥接
类型已下沉到 L1_0_definitions.types.vision.shape.shape_models。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.vision.shape.shape_models import (
    LayerType,
    ShapeCategory,
    LayerBlock,
    Shape,
    LayeredImage,
)

__all__ = [
    "LayerType",
    "ShapeCategory",
    "LayerBlock",
    "Shape",
    "LayeredImage",
]
