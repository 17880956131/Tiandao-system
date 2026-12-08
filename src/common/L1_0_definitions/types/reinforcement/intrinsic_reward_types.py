# -*- coding: utf-8 -*-
"""内在动机奖励 — 类型定义（L1 定义层）

从 L4_1_models.reinforcement_learning.motivation.intrinsic_reward 下沉的纯数据类型，包含：
  - IntrinsicRewardConfig: 内在动机奖励配置
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class IntrinsicRewardConfig:
    curiosity_weight: float = 0.5
    empowerment_weight: float = 0.2
    count_based_weight: float = 0.2
    info_gain_weight: float = 0.1
    extrinsic_weight: float = 1.0
    state_embedding_dim: int = 64
    curiosity_hidden_dim: int = 128
    count_based_epsilon: float = 0.001
    empowerment_n_actions: int = 10
    empowerment_horizon: int = 3
    reward_scale: float = 1.0
    max_intrinsic_reward: float = 10.0
