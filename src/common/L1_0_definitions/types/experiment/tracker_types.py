# -*- coding: utf-8 -*-
"""实验进度跟踪 — 类型定义（L1 定义层）

从 L5_2_services.experiment.progress.tracker 下沉的纯数据类型，包含：
  - ExperimentRecord: 实验记录
  - KeepOrDiscardDecision: 保留/丢弃决策
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


from common.L4_0_engines.infra.logging.experiment_logger import ExperimentRecord


@dataclass
class KeepOrDiscardDecision:
    experiment_idx: int = 0
    keep: bool = False
    reason: str = ""
    val_metric: float = 0.0
    best_so_far: float = 0.0
    improvement: float = 0.0
    threshold: float = 0.0
    rollback_needed: bool = False
