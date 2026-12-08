# -*- coding: utf-8 -*-
"""智能评估维度类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict


class IntelligenceDimension(Enum):
    LEARNING = "learning"
    REASONING = "reasoning"
    ADAPTATION = "adaptation"
    CREATIVITY = "creativity"
    GENERALIZATION = "generalization"


@dataclass
class DimensionMetrics:
    learning: float = 0.0
    reasoning: float = 0.0
    adaptation: float = 0.0
    creativity: float = 0.0
    generalization: float = 0.0


from common.L3_0_base.models_cognitive.evaluation._types import EvaluationMetrics


__all__ = ["IntelligenceDimension", "DimensionMetrics", "EvaluationMetrics"]
