# -*- coding: utf-8 -*-
"""天兵系统类型 — 从 L1 定义层重导出

P2-7: TaskPriority 已下沉到 L1，消除 L1→systems 循环导入。
"""
from common.L1_0_definitions.types.task_types import TaskPriority

__all__ = ["TaskPriority"]
