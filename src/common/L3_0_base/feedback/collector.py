# -*- coding: utf-8 -*-
from __future__ import annotations

from collections import deque
from typing import Any, Dict

import numpy as np

from common.L3_0_base import BaseModule
from common.L3_0_base.feedback.signal import FeedbackSignal


class FeedbackCollectorL313(BaseModule):
    def __init__(self, window_size: int = 50):
        super().__init__()
        self._signals: deque = deque(maxlen=window_size)
        self._aggregated: Dict[str, dict] = {}

    def collect(self, signal: FeedbackSignal):
        self._signals.append(signal)
        for k, v in signal.custom_metrics.items():
            if k not in self._aggregated:
                self._aggregated[k] = {"sum": 0.0, "count": 0}
            self._aggregated[k]["sum"] += v
            self._aggregated[k]["count"] += 1

    def aggregate(self, window: int = 10) -> Dict[str, float]:
        if not self._signals:
            return {}
        recent = list(self._signals)[-window:]
        n = len(recent)
        return {
            "mean_loss": sum(s.loss for s in recent) / n,
            "mean_accuracy": sum(s.accuracy for s in recent) / n,
            "mean_throughput": sum(s.throughput for s in recent) / n,
            "mean_latency": sum(s.latency_ms for s in recent) / n,
            "rejection_rate": sum(s.rejection_rate for s in recent) / n,
        }

    def get_improvement_score(self, window: int = 10) -> float:
        if len(self._signals) < window * 2:
            return 0.5
        recent = list(self._signals)
        old_loss = np.mean([s.loss for s in recent[-2*window:-window]])
        new_loss = np.mean([s.loss for s in recent[-window:]])
        if old_loss == 0:
            return 0.5
        improvement = (old_loss - new_loss) / old_loss
        return float(np.clip(improvement, -1.0, 1.0))

    def reset(self):
        self._signals.clear()
        self._aggregated.clear()
