# -*- coding: utf-8 -*-
"""
ManusTiangongExecutor — 天工执行器 薄壳重导出

正本: common/L4_0_engines/pipelines/execution/tiangong.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 98.4% 重复 L4 版本，改为重导出
"""
from common.L4_0_engines.pipelines.execution.tiangong import (
    TaskPlan,
    ExecutionTrace,
    ManusTiangongExecutor,
)

__all__ = [
    "TaskPlan",
    "ExecutionTrace",
    "ManusTiangongExecutor",
]
