# -*- coding: utf-8 -*-
"""薄壳重导出: 统一感知循环类型
从 L1 定义层重导出类型，保持 L4 导入路径兼容。
"""
from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import (
    PerceptionData,
    PerceptionLoopState,
    ActionPlan,
    FeedbackData,
    VerificationReport,
    InputVerificationReport,
    LoopPhase,
    TaskState,
)

# 兼容别名: CognitiveState → PerceptionLoopState
CognitiveState = PerceptionLoopState

__all__ = [
    "PerceptionData",
    "CognitiveState",
    "PerceptionLoopState",
    "ActionPlan",
    "FeedbackData",
    "VerificationReport",
    "InputVerificationReport",
    "LoopPhase",
    "TaskState",
]
