# -*- coding: utf-8 -*-
"""反思闭环类型定义 — L1 定义层版本

从 L4_1_models.transformer.reflection.closed.loop 下沉的纯类型:
  ReflectionState (Enum)
  ExecutionTrace / ReflectionResult / AttentionBias (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import time


class ReflectionState(Enum):
    """反思状态"""
    IDLE = "idle"
    REASONING = "reasoning"
    ERROR_DETECTED = "error_detected"
    ANALYZING = "analyzing"
    ADJUSTING = "adjusting"


from common.L4_0_engines.pipelines.execution.tiangong import ExecutionTrace


@dataclass
class ReflectionResult:
    """反思结果"""
    error_detected: bool
    error_location: Optional[int] = None
    root_cause: Optional[str] = None
    suggestion: Optional[str] = None
    reflection_bias: Optional[Any] = None
    confidence: float = 0.0


@dataclass
class AttentionBias:
    """注意力偏置"""
    bias_matrix: Any  # torch.Tensor [batch, heads, seq_len, seq_len]
    strength: float = 1.0
    decay: float = 0.9


__all__ = [
    "ReflectionState",
    "ExecutionTrace",
    "ReflectionResult",
    "AttentionBias",
]
