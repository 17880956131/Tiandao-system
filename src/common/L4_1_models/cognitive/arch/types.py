# -*- coding: utf-8 -*-
"""认知架构类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.cognitive.arch_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.cognitive.arch_types import (
    CognitiveProcessingPhase,
    ProcessingMode,
    ProcessingResult,
    SystemStatus,
)

__all__ = [
    "CognitiveProcessingPhase",
    "ProcessingMode",
    "ProcessingResult",
    "SystemStatus",
]
