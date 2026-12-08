# -*- coding: utf-8 -*-
"""
异构计算任务代理 — 调度器模块 薄壳

正本: common/L4_0_engines/pipelines/tasks/task_broker.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 98.2% 重复 L4 版本，改为重导出
"""
from __future__ import annotations

from common.L4_0_engines.pipelines.tasks.task_broker import (
    TaskQueue,
    HPCJobSubmitter,
    BrokerTask,
    BrokerTaskType,
    TaskStatus,
    TaskPriority,
    QueueBackend,
    HeterogeneousTaskBroker,
)

__all__ = [
    "TaskQueue",
    "HPCJobSubmitter",
    "BrokerTask",
    "BrokerTaskType",
    "TaskStatus",
    "TaskPriority",
    "QueueBackend",
    "HeterogeneousTaskBroker",
]
