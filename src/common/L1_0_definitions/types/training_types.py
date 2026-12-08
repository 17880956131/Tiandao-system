# -*- coding: utf-8 -*-
"""训练优化子系统 - 类型定义（L1 定义层）

从 core/training_types.py 下沉的纯数据类型，包含：
  - DifficultyLevel: 任务难度级别
  - DistilledSkill: 蒸馏技能
  - CurriculumEntry: 课程条目
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Callable

import numpy as np


class DifficultyLevel(Enum):
    TRIVIAL = 0
    BEGINNER = 1
    NOVICE = 2
    INTERMEDIATE = 3
    ADVANCED = 4
    EXPERT = 5
    MASTER = 6
    GRANDMASTER = 7
    EASY = 'EASY'
    HARD = 'HARD'
    MEDIUM = 'MEDIUM'


@dataclass
class DistilledSkill:
    skill_id: str
    source_agent: str
    target_agent: str
    concept: str
    soft_labels: np.ndarray
    confidence: float
    temperature: float
    timestamp: float = field(default_factory=time.time)
    distilled_count: int = 1
    success_rate: float = 0.0

    def __post_init__(self):
        if isinstance(self.soft_labels, list):
            self.soft_labels = np.array(self.soft_labels, dtype=np.float32)
        self._validate_no_executable()

    def _validate_no_executable(self) -> None:
        for field_name, value in self.__dict__.items():
            if callable(value):
                raise ValueError(
                    f"DistilledSkill 禁止包含可执行字段 '{field_name}': "
                    f"Skill 是纯数据载体，不能包含函数/方法/类等可执行代码"
                )
            if isinstance(value, (dict, list)):
                self._recursive_check(field_name, value)

    def _recursive_check(self, parent: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, val in value.items():
                if callable(val):
                    raise ValueError(
                        f"DistilledSkill 嵌套字段 '{parent}.{key}' 禁止可执行代码"
                    )
                if isinstance(val, (dict, list)):
                    self._recursive_check(f"{parent}.{key}", val)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if callable(item):
                    raise ValueError(
                        f"DistilledSkill 列表字段 '{parent}[{i}]' 禁止可执行代码"
                    )
                if isinstance(item, (dict, list)):
                    self._recursive_check(f"{parent}[{i}]", item)

    def __setattr__(self, name: str, value: Any) -> None:
        if callable(value):
            raise ValueError(
                f"禁止为 DistilledSkill 设置可执行属性 '{name}': "
                f"Skill 是纯数据载体，不能包含函数/方法/类"
            )
        super().__setattr__(name, value)


# P1-2 fix: CurriculumEntry 下沉至 L1，消除 L1↔L2 循环导入
@dataclass
class CurriculumEntry:
    skill_id: str
    level: DifficultyLevel
    prerequisite_ids: list = field(default_factory=list)
    unlock_accuracy: float = 0.8
    max_retries: int = 5
    training_params: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    difficulty: Any = None
    metadata: Any = None
    score: Any = None
    success: Any = None
    task: Any = None
    timestamp: Any = None


__all__ = ["DifficultyLevel", "DistilledSkill", "CurriculumEntry"]