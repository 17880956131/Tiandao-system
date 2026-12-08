"""学习编排器 — 已降解为薄壳（重导出真实实现）

正本已下沉到 common.L2_0_tools.training.learn.orchestrator.core。
本文件保留兼容入口。

整改记录：
  - 2026-07-XX: 标记为薄壳重导出
"""
from __future__ import annotations

from typing import Optional

from common.L1_0_definitions.types.learn.orchestrator.types import LearnPhase, LearnTrace
from .learn.orchestrator.core import UnifiedLearnOrchestrator

__all__ = [
    "LearnPhase",
    "LearnTrace",
    "UnifiedLearnOrchestrator",
    "get_learn_orchestrator",
]


_orchestrator: Optional[UnifiedLearnOrchestrator] = None


def get_learn_orchestrator(data_dir: Optional[str] = None) -> UnifiedLearnOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = UnifiedLearnOrchestrator(data_dir=data_dir)
        _orchestrator.bootstrap()
    return _orchestrator
