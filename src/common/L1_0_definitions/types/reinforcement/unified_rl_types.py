# -*- coding: utf-8 -*-
"""统一强化学习 — 类型定义（L1 定义层）

从 L4_1_models.reinforcement_learning.unified_rl 下沉的纯数据类型，包含：
  - UnifiedRLConfig: 统一强化学习配置
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class UnifiedRLConfig:
    algorithm: str = "ppo"
    state_dim: int = 128
    action_dim: int = 10
    use_intrinsic_reward: bool = True
    intrinsic_weight: float = 0.5
    use_hierarchical: bool = False
    n_options: int = 4
    use_prioritized_replay: bool = True
    buffer_capacity: int = 100000
    use_n_step: bool = False
    n_step: int = 3
    gamma: float = 0.99
    learning_rate: float = 3e-4
    ppo_config: Optional[Any] = None
    intrinsic_config: Optional[Any] = None
