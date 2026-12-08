# -*- coding: utf-8 -*-
"""多模态 Transformer 类型定义 — re-export 桥接

纯类型已下沉到 L1_0_definitions.types.multimodal.transformer_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.multimodal.transformer_types import (
    MultimodalConfig,
    MultimodalInput,
    MultimodalOutput,
    EncoderOutput,
    WorldModelOutput,
)

__all__ = [
    "MultimodalConfig",
    "MultimodalInput",
    "MultimodalOutput",
    "EncoderOutput",
    "WorldModelOutput",
]