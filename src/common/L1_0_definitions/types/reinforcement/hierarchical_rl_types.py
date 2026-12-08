# -*- coding: utf-8 -*-
"""分层强化学习 — 类型定义（L1 定义层）

从 L4_1_models.reinforcement_learning.hierarchical_rl 下沉的纯数据类型，包含：
  - Option: 时间抽象选项
  - Subgoal: 子目标
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Option:
    name: str
    policy: Any
    initiation_set: Optional[Any] = None
    termination_prob: float = 0.1
    reward_bonus: float = 0.0
    steps_executed: int = 0
    total_reward: float = 0.0


@dataclass
class Subgoal:
    state: Any
    name: str
    reward: float = 1.0
    visit_count: int = 0
    success_count: int = 0
