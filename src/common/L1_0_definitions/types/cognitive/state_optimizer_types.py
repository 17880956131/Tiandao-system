# -*- coding: utf-8 -*-
"""认知状态优化器 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.state.optimizer 下沉的纯数据类型，包含：
  - OptimizationStep: 优化步骤
  - OptimizeResult: 优化结果
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class OptimizationStep:
    step_id: int
    before_clarity: float
    after_clarity: float
    delta: float
    effective_lr: float
    nat_grad_norm: float
    updated_dimensions: List[str]
    strategy: str
    timestamp: float = 0.0


@dataclass
class OptimizeResult:
    before_clarity: float
    after_clarity: float
    optimized_state: Dict[str, float]
    before_state: Dict[str, float]
    clarity_delta: float
    steps_taken: int
    optimization_report: Any
    trajectory: List[OptimizationStep]
    summary: str
    elapsed_s: float
