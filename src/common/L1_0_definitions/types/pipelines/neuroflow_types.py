# -*- coding: utf-8 -*-
"""神经流验证 — 类型定义（L1 定义层）

从 L4_0_engines.pipelines.neuroflow.verify 下沉的纯数据类型，包含：
  - NeuroVerificationReport: 神经验证报告
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class NeuroVerificationReport:
    consistency_score: float
    flow_reversibility: float
    triple_passed: bool
    triple_any_passed: bool
    neuro_flow_passed: bool
    all_four_passed: bool
    flow_trajectory_mse: float
    phi_delta: float
    coherence: float
    entropy: float
    purity: float
    timestamp: float = field(default_factory=time.time)
