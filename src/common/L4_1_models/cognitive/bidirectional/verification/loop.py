# -*- coding: utf-8 -*-
"""
双向验证闭环模块 - Bidirectional Verification Loop

实现完整的双向验证流程：
1. 多模态感知输入 → 三线验证(输入) → 认知意识矩阵 → 三线验证(输出) → 多模态感知执行输出检查

架构设计：
- 输入层：多模态感知输入（视觉、语音、文本、传感器）
- 验证层1：输入验证（确保输入数据的一致性和可靠性）
- 处理层：认知意识矩阵（核心认知处理）
- 决策层：执行决策生成
- 验证层2：输出验证（确保决策的安全性和合理性）
- 输出层：多模态输出检查（最终输出验证）

子模块拆分（每个 ≤200 行）：
- bidirectional_loop_components.py：状态枚举、数据类、处理器组件
- bidirectional_loop_core.py：BiprocessalVerificationLoop 核心闭环实现
"""

from common.L4_1_models.cognitive.bidirectional.loop.components import (
    LoopState, InputMode, OutputMode,
    MultimodalInput, MultimodalOutput, LoopMetrics,
    CognitiveMatrix, PerceptionInputProcessor, OutputChecker
)
from common.L4_1_models.cognitive.bidirectional.loop.core import BidirectionalVerificationLoop

__all__ = [
    "LoopState", "InputMode", "OutputMode",
    "MultimodalInput", "MultimodalOutput", "LoopMetrics",
    "CognitiveMatrix", "PerceptionInputProcessor", "OutputChecker",
    "BidirectionalVerificationLoop"
]
