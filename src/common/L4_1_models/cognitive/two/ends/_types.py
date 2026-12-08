# -*- coding: utf-8 -*-
"""认知-执行两端的类型定义 — 向后兼容层

2026-08-14（代码库独立审计登记与规则更新专项方案 §4.8）：
- Action/Observation 权威定义下沉至 L3 `common.L3_0_base.models_cognitive.embodied._types`
  （原 L3 反向 import L4 形成循环，已修复；此处 re-export 兼容旧导入路径）
- AlignmentState 为本模块独有类型，保留本地定义
"""
import numpy as np
from dataclasses import dataclass

from common.L3_0_base.models_cognitive.embodied._types import (
    Action,
    Observation,
)
from common.L3_0_base.models_cognitive.embodied.execution import ActionType


@dataclass
class AlignmentState:
    target_state: np.ndarray
    execution_state: np.ndarray
    cognitive_state: np.ndarray
    gap: np.ndarray
    gap_norm: float
    step: int


__all__ = ["Action", "Observation", "AlignmentState", "ActionType"]
