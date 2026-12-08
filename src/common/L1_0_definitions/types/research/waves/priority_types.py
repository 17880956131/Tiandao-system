# -*- coding: utf-8 -*-
"""Wave Priority Scheduler — 类型定义（L1 定义层）

从 L4_0_engines.research.waves.wave.priority.scheduler 下沉的纯数据类型，包含：
  - WavePriorityLevel: 波优先级枚举
  - PriorityTask: 优先级任务
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


class WavePriorityLevel(Enum):
    CRITICAL = 1
    HIGH = 2
    MEDIUM = 3
    LOW = 4

    def __lt__(self, other):
        return self.value < other.value


from common.L3_0_base.base.agent.agent import PriorityTask
