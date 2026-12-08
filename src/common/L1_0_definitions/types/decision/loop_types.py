# -*- coding: utf-8 -*-
"""决策执行循环类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


from common.L1_0_definitions.types.cognitive.loop_components import LoopState


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import PerceptionData


@dataclass
class Decision:
    action_type: str
    action_parameters: Dict[str, Any]
    confidence: float
    reasoning: Optional[str] = None


from common.L1_0_definitions.types.programming_types import ExecutionResult


# 域前缀别名 — 消除与 cognitive/loop_components / perception_loop 的命名歧义
DecisionLoopState = LoopState
DecisionPerceptionData = PerceptionData
DecisionExecutionResult = ExecutionResult

__all__ = ["LoopState", "PerceptionData", "Decision", "ExecutionResult",
           "DecisionLoopState", "DecisionPerceptionData", "DecisionExecutionResult"]
