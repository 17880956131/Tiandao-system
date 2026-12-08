# -*- coding: utf-8 -*-
"""
性能优化工具包
"""

from .cpu_optimization import (
    optimize_for_cpu,
    get_current_cpu_settings,
    benchmark_cpu_perf,
)

__all__ = [
    "optimize_for_cpu",
    "get_current_cpu_settings",
    "benchmark_cpu_perf",
]
