# -*- coding: utf-8 -*-
"""
收敛优化调度器 — 薄壳

正本: common/L2_0_tools/training/optimization/convergence_optimizer.py
L5 扩展: 基类从 ToolBase 换为 BaseModule

整改记录:
  - 2026-07-09: 97.6% 重复 L2 版本，改为薄壳继承
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L2_0_tools.training.optimization.convergence_optimizer import (
    ResidualCorrector as _ResidualCorrector,
    ConstraintPropagator as _ConstraintPropagator,
    UncertaintyQuantifier as _UncertaintyQuantifier,
)


from common.L2_0_tools.training.optimization.convergence_optimizer import ResidualCorrector


from common.L2_0_tools.training.optimization.convergence_optimizer import ConstraintPropagator


from common.L2_0_tools.training.optimization.convergence_optimizer import UncertaintyQuantifier


__all__ = [
    "ResidualCorrector",
    "ConstraintPropagator",
    "UncertaintyQuantifier",
]
