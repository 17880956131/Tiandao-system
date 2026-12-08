# -*- coding: utf-8 -*-
"""编排模式类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class OrchestrationMode(Enum):
    ONE_TO_N = "1_to_n"
    N_TO_ONE = "n_to_1"
    N_TO_N = "n_to_n"


class CollaborationType(Enum):
    PIPELINE_WITH_FEEDBACK = "pipeline_with_feedback"
    PARALLEL_VOTING = "parallel_voting"
    HIERARCHICAL = "hierarchical"


__all__ = ["OrchestrationMode", "CollaborationType"]
