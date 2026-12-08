# -*- coding: utf-8 -*-
"""
性能约束解码器 — 兼容性壳

已迁移到 engines/hardware/performance_constrained_decoder.py
此处保留 re-export 以保持向后兼容。
"""
from __future__ import annotations

from common.L5_2_services.performance.constrained.decoder import (
    ConstraintViolation,
    KernelConstraintReport,
    PerformanceConstrainedDecoder,
)

__all__ = [
    "ConstraintViolation",
    "KernelConstraintReport",
    "PerformanceConstrainedDecoder",
]
