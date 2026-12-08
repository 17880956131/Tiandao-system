# -*- coding: utf-8 -*-
"""意识收敛 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.consciousness.variants.convergence 下沉的纯数据类型，包含：
  - ConvergenceResult: 收敛结果
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConvergenceResult:
    coherence_gap: float
    alignment_quality: float
    cross_consistency: float
    divergence_detected: bool
    recommended_action: str
