# -*- coding: utf-8 -*-
"""经验缓冲区 — 类型定义（L1 定义层）

从 L4_1_models.reinforcement_learning.buffer 下沉的纯数据类型，包含：
  - Experience: 经验元组
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Experience:
    state: Any = None
    action: int = 0
    reward: float = 0.0
    next_state: Any = None
    done: bool = False
    priority: float = 1.0
    weight: float = 1.0
    timestamp: 'Any' = None
