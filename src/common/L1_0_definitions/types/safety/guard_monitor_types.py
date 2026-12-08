# -*- coding: utf-8 -*-
"""安全守护监控 — 类型定义（L1 定义层）

从 L4_0_engines.safety.guard.monitor 下沉的纯数据类型，包含：
  - AnomalyReport: 异常报告
"""
from __future__ import annotations
from typing import Any  # p1-cleanup auto

from dataclasses import dataclass


@dataclass
class AnomalyReport:
    anomaly: bool
    reason: str = ""
    nan_count: int = 0
    inf_count: int = 0
    norm_before: float = 0.0
    norm_after: float = 0.0
    norm_ratio: float = 1.0
    step: int = 0
    auto_rollback_triggered: 'Any' = None
    baseline_mean: 'Any' = None
    baseline_std: 'Any' = None
    current_value: 'Any' = None
    detected: 'Any' = None
    deviation_sigma: 'Any' = None
    metric: 'Any' = None
    recommendation: 'Any' = None
