# -*- coding: utf-8 -*-
"""性能约束解码器 — 类型定义（L1 定义层）

从 L5_2_services.performance.constrained.decoder 下沉的纯数据类型，包含：
  - ConstraintViolation: 约束违规
  - KernelConstraintReport: 内核约束报告
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ConstraintViolation:
    constraint: str
    current_value: float
    limit: float
    utilization: float
    severity: str = "ok"
    suggestion: str = ""


@dataclass
class KernelConstraintReport:
    block_dim: Tuple[int, ...]
    threads_per_block: int
    shared_memory_per_block: int
    registers_per_thread: int
    total_violations: int = 0
    violations: List[ConstraintViolation] = field(default_factory=list)
    occupancy_estimate: float = 0.0
    occupancy_limited_by: str = ""
    bank_conflict_estimate: float = 0.0
    coalescing_score: float = 0.0
    overall_score: float = 1.0
    recommended_block_dim: Optional[Tuple[int, ...]] = None
    recommended_shared_mem: int = 0
    recommended_regs: int = 0
