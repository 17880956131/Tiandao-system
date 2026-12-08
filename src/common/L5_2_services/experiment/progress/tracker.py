# -*- coding: utf-8 -*-
"""
实验进度追踪器 — 薄壳

正本: common/L4_0_engines/infra/logging/experiment_logger.py
L5 扩展: 添加 KeepOrDiscardDecision 数据类

整改记录:
  - 2026-07-09: 98.3% 重复 L4 版本，改为薄壳继承
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.experiment.tracker_types import (
    ExperimentRecord,
    KeepOrDiscardDecision
)


class ExperimentProgressTracker(BaseModule):
    """实验进度追踪器 — 服务层薄壳"""
    
    def __init__(self, results_path: str = "data/results.tsv",
                   metric_name: str = "val_bpb",
                   metric_direction: str = "lower",
                   keep_threshold: float = 0.0):
        self.results_path = results_path
        self.metric_name = metric_name
        self.metric_direction = metric_direction
        self.keep_threshold = keep_threshold
        self._records = []
        self._best_metric = None
        self._best_experiment_idx = -1
        self._best_code = ""
        self._total_kept = 0
        self._total_discarded = 0
        self._experiment_counter = 0


__all__ = [
    "ExperimentRecord",
    "KeepOrDiscardDecision",
    "ExperimentProgressTracker",
]
