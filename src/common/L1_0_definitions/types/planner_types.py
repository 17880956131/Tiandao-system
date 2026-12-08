# -*- coding: utf-8 -*-
"""
规划器数据类型模块
"""

import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class PlannerMode(Enum):
    """规划器模式"""
    ACTION = "action"
    TASK = "task"


@dataclass
class TimePoint:
    """时间点"""
    timestamp: float
    datetime: datetime.datetime
    description: Optional[str] = None

    def __post_init__(self):
        if self.datetime is None:
            self.datetime = datetime.datetime.fromtimestamp(self.timestamp)


@dataclass
class TimeInterval:
    """时间区间"""
    start: TimePoint
    end: TimePoint
    is_allocated: bool = False
    allocated_task: Optional[str] = None

    @property
    def duration(self) -> float:
        return self.end.timestamp - self.start.timestamp

    def overlaps_with(self, other: 'TimeInterval') -> bool:
        return (self.start.timestamp < other.end.timestamp and
                self.end.timestamp > other.start.timestamp)


@dataclass
class PlannedTask:
    """计划任务"""
    id: str
    name: str
    description: str
    priority: int = 2
    estimated_duration: float = 3600.0
    dependencies: List[str] = None
    status: str = "pending"
    time_interval: Optional[TimeInterval] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    actual_duration: Optional[float] = None

    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []


@dataclass
class PlanningResult:
    """规划结果"""
    success: bool
    tasks: List[PlannedTask]
    conflicts: List[str]
    schedule: Dict[str, TimeInterval]


__all__ = [
    'PlannerMode', 'TimePoint', 'TimeInterval',
    'PlannedTask', 'PlanningResult'
]
