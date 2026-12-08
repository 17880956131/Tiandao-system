# -*- coding: utf-8 -*-
"""memory_optimizer other - 全局便捷入口"""
from __future__ import annotations

from typing import Optional

from common.L5_0_core.memory.optimizer.core import MemoryOptimizer
from common.L5_0_core.memory.optimizer.types import OptimizationReport


_global_optimizer: Optional[MemoryOptimizer] = None


def get_memory_optimizer(
    age_threshold_hours: float = 24.0,
    project_root: Optional[str] = None,
) -> MemoryOptimizer:
    """获取全局记忆优化器实例"""
    global _global_optimizer
    if _global_optimizer is None:
        _global_optimizer = MemoryOptimizer(
            age_threshold_hours=age_threshold_hours,
            project_root=project_root,
        )
    return _global_optimizer


def optimize_if_needed() -> OptimizationReport:
    """便捷入口: 如果记忆超过一天则执行优化"""
    return get_memory_optimizer().run_if_needed()


def optimize_now(force: bool = False) -> OptimizationReport:
    """便捷入口: 立即执行优化"""
    return get_memory_optimizer().run_now(force=force)


__all__ = [
    "get_memory_optimizer",
    "optimize_if_needed",
    "optimize_now",
]
