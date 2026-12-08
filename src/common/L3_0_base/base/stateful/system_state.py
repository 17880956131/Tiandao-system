# -*- coding: utf-8 -*-
"""
系统运行时状态 — 统一真相源

提取 cognitive_state_bus.py 和 storage_layer.py 中完全相同的 SystemState 定义。
注意：这与 CognitiveState（认知状态）是不同概念：
  - CognitiveState: 认知状态（注意力/能量/一致性等）
  - SystemState: 系统运行时状态（认知矩阵/世界状态/观测/动作等）

用法:
    from common.L3_0_base.base.stateful.system_state import SystemState
    state = SystemState()
    state.cognitive_matrix = np.zeros((64, 64))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class SystemState:
    """系统运行时状态 - 统一定义

    包含系统运行时的核心状态数据：
    - cognitive_matrix: 认知矩阵
    - world_state: 世界状态
    - current_observation: 当前观测
    - last_action: 上次动作
    - last_reward: 上次奖励
    - step_count: 步骤计数
    """
    cognitive_matrix: Optional[np.ndarray] = None
    world_state: Optional[np.ndarray] = None
    current_observation: Optional[np.ndarray] = None
    last_action: int = 0
    last_reward: float = 0.0
    step_count: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)
    ERROR: 'Any' = None
    INITIALIZING: 'Any' = None
    PAUSED: 'Any' = None
    RUNNING: 'Any' = None
    SHUTTING_DOWN: 'Any' = None
    STOPPED: 'Any' = None
    UNINITIALIZED: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cognitive_matrix": self.cognitive_matrix is not None,
            "world_state": self.world_state is not None,
            "current_observation": self.current_observation is not None,
            "last_action": self.last_action,
            "last_reward": self.last_reward,
            "step_count": self.step_count,
        }


__all__ = ["SystemState"]
