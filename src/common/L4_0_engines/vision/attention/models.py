# -*- coding: utf-8 -*-
"""注意力流数据模型 — re-export 桥接
类型已下沉到 L1_0_definitions.types.vision.attention.attention_flow。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.vision.attention.attention_flow import (
    MotionPattern,
    AttentionLevel,
    AttentionBlock,
    AttentionFlowResult,
)

__all__ = [
    "MotionPattern",
    "AttentionLevel",
    "AttentionBlock",
    "AttentionFlowResult",
]
