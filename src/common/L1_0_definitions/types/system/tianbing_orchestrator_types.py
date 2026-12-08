# -*- coding: utf-8 -*-
"""天兵 VM 编排器共享数据类型 — 从 L5_2_services/tianbing/vm/orchestrator.py 下沉"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ExecutionTaskResult:
    """天兵任务执行结果"""
    task_id: str = ""
    node_id: str = ""
    success: bool = False
    output: Any = None
    elapsed_ms: float = 0.0
    error: str = ""


__all__ = ["ExecutionTaskResult"]

TianbingTaskResult = ExecutionTaskResult  # [品牌兼容] 旧名别名指向同一类（新代码请用 ExecutionTaskResult）
