# -*- coding: utf-8 -*-
"""策略优化 — 类型定义（L1 定义层）

从 L4_1_models.reinforcement_learning.algorithms.policy_optimization 下沉的纯数据类型，包含：
  - PPOConfig: PPO 超参数配置
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 64
    hidden_dim: int = 128
    value_hidden_dim: int = 128
