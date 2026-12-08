# -*- coding: utf-8 -*-
"""任务分类类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List


class TaskCategory(Enum):
    SYSTEM = "system"
    AUTOMATION = "automation"
    EXECUTION = "execution"
    DATA = "data"
    MODELING = "modeling"
    MONITORING = "monitoring"
    TOOLS = "tools"
    PLANNING = "planning"


class TaskPriorityLevel(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    TRIVIAL = "trivial"


@dataclass
class TaskClassification:
    task_id: str
    category: TaskCategory
    priority_level: TaskPriorityLevel
    subcategory: str = ""
    tags: List[str] = field(default_factory=list)
    confidence: float = 0.0


__all__ = ["TaskCategory", "TaskPriorityLevel", "TaskClassification"]
