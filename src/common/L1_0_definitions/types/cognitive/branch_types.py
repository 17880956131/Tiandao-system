# -*- coding: utf-8 -*-
"""分支预测类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class BranchOutcome(Enum):
    TAKEN = "taken"
    NOT_TAKEN = "not_taken"
    UNCERTAIN = "uncertain"


class PredictionConfidence(Enum):
    LOW = 0.2
    MEDIUM = 0.5
    HIGH = 0.8
    VERY_HIGH = 0.95


__all__ = ["BranchOutcome", "PredictionConfidence"]
