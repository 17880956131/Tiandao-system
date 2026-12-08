# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import threading
from collections import deque
from typing import Any, Dict

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase


class SystemMonitor(ToolBase):
    def __init__(self, window_size: int = 100):
        super().__init__()
        self._window_size = window_size
        self._latencies: deque = deque(maxlen=window_size)
        self._request_times: deque = deque(maxlen=window_size)
        self._error_count = 0
        self._request_count = 0
        self._queue_depth = 0
        self._lock = threading.Lock()

    def record_request(self, latency_ms: float, is_error: bool = False):
        with self._lock:
            self._latencies.append(latency_ms)
            self._request_times.append(time.time())
            self._request_count += 1
            if is_error:
                self._error_count += 1

    def set_queue_depth(self, depth: int):
        self._queue_depth = depth

    def get_throughput(self) -> float:
        with self._lock:
            if len(self._request_times) < 2:
                return 0.0
            span = self._request_times[-1] - self._request_times[0]
            return len(self._request_times) / span if span > 0 else 0.0

    def get_latency_p50(self) -> float:
        if not self._latencies:
            return 0.0
        return float(np.percentile(list(self._latencies), 50))

    def get_latency_p99(self) -> float:
        if not self._latencies:
            return 0.0
        return float(np.percentile(list(self._latencies), 99))

    def get_error_rate(self) -> float:
        if self._request_count == 0:
            return 0.0
        return self._error_count / self._request_count

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "throughput_rps": round(self.get_throughput(), 2),
            "latency_p50_ms": round(self.get_latency_p50(), 1),
            "latency_p99_ms": round(self.get_latency_p99(), 1),
            "error_rate": round(self.get_error_rate(), 4),
            "queue_depth": self._queue_depth,
            "total_requests": self._request_count,
        }

    def reset(self):
        with self._lock:
            self._latencies.clear()
            self._request_times.clear()
            self._error_count = 0
            self._request_count = 0
