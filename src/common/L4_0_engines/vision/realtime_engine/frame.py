# -*- coding: utf-8 -*-
"""视觉引擎数据模型 — re-export 桥接
类型已下沉到 L1_0_definitions.types.vision.frame.visual_frame。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.vision.frame.visual_frame import (
    RenderMode,
    QualityLevel,
    VisualFrame,
    InferenceResult,
)

__all__ = [
    "RenderMode",
    "QualityLevel",
    "VisualFrame",
    "InferenceResult",
]
