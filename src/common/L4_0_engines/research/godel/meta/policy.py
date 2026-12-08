# -*- coding: utf-8 -*-
"""Gödel Agent 可学习 Meta-Policy — 强化学习替代硬编码启发式规则

从硬编码阈值决策 → PPO 学习的策略网络:
  原实现: if loss_up > 1.1 → 降LR; if entropy < 0.3 → 增强Hilbert
  新实现: state_vector → ActorCritic → PPO 学习最优参数调整策略

状态空间 (6维):
  [loss_trend, loss_volatility, entropy, weight_health, coherence, last_action_utility]

动作空间 (5种):
  0=no_op, 1=update_lr_down, 2=update_lr_up,
  3=update_hilbert_coherence, 4=update_stack_threshold

学习算法: PPO-Clip (复用 reinforcement_learning/policy_optimization.py)
"""

from __future__ import annotations

import numpy as np
from collections import deque
from typing import Dict, Any, List, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L4_1_models.reinforcement_learning.algorithms.policy_optimization import (
    PPOAgent, PPOConfig,
)


META_ACTION_NAMES = [
    "no_op", "update_lr_down", "update_lr_up",
    "update_hilbert_coherence", "update_stack_threshold",
]

META_STATE_DIM = 6
META_ACTION_DIM = len(META_ACTION_NAMES)


def extract_meta_state(snapshot) -> np.ndarray:
    """从 AgentSnapshot 提取 6 维状态向量

    特征工程（归一化到 [0,1] 范围）:
      0: loss_trend       — 最近损失的线性趋势 (sigmoid)
      1: loss_volatility  — 损失方差 (tanh)
      2: entropy          — Born 熵 (直接使用)
      3: weight_health    — 权重健康评分 / 100
      4: coherence        — 相干性评分 (直接使用)
      5: last_utility     — 上次效用 (clamp到 [0,100])
    """
    features = np.zeros(META_STATE_DIM, dtype=np.float32)

    losses = getattr(snapshot, 'recent_losses', []) or []
    if len(losses) >= 4:
        half = len(losses) // 2
        first = np.mean(losses[:half])
        second = np.mean(losses[half:])
        diff = second - first
        features[0] = float(1.0 / (1.0 + np.exp(-diff * 5.0)))
        features[1] = float(np.tanh(np.std(losses) * 2.0))

    features[2] = float(getattr(snapshot, 'hilbert_entropy', 0.5))

    ws = getattr(snapshot, 'weight_stats', {}) or {}
    features[3] = float(ws.get('health_score', 100.0)) / 100.0

    features[4] = float(getattr(snapshot, 'coherence_score', 0.5))

    features[5] = min(max(
        float(getattr(snapshot, 'understanding_score', 50.0)) / 100.0, 0.0), 1.0)

    return features


class GodelMetaPolicy(BaseModule):
    """Gödel 可学习元策略 — PPO 驱动的最优参数调整决策

    替代 GödelDecisionEngine 中的硬编码启发式规则，
    从历史决策中学习最优调节策略。

    用法:
      meta = GodelMetaPolicy()
      state = extract_meta_state(snapshot)
      action_idx = meta.get_action(state)
      action = META_ACTION_NAMES[action_idx]

      # 执行动作后
      reward = compute_utility_change(utility_before, utility_after)
      meta.observe(state, action_idx, reward, next_state, done)
      meta.update()
    """

    def __init__(self, lr: float = 1e-4, gamma: float = 0.95,
                 update_freq: int = 8):
        super().__init__()
        self._ppo = PPOAgent(
            state_dim=META_STATE_DIM,
            action_dim=META_ACTION_DIM,
            config=PPOConfig(
                lr=lr, gamma=gamma, n_epochs=2,
                batch_size=16, hidden_dim=32, value_hidden_dim=32,
                clip_eps=0.15, ent_coef=0.02, gae_lambda=0.9,
            ),
        )
        self._update_freq = update_freq
        self._step_count = 0
        self._total_reward = 0.0
        self._reward_history: deque = deque(maxlen=200)
        self._action_counts: Dict[int, int] = {i: 0 for i in range(META_ACTION_DIM)}

    def get_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """选择元动作 (0-4)"""
        if eval_mode:
            return self._ppo.get_action_eval(state)
        return self._ppo.get_action(state)

    def step(self, state: np.ndarray) -> Tuple[int, float, float]:
        """PPO 式采样 (action, log_prob, value)"""
        action, log_prob, value, _ = self._ppo.policy.get_action_and_log_prob(state)
        return action, log_prob, value

    def observe(self, state: np.ndarray, action: int, reward: float,
                next_state: np.ndarray, done: bool):
        """记录一次决策-反馈"""
        self._step_count += 1
        self._total_reward += reward
        self._reward_history.append(reward)
        self._action_counts[action] += 1

        _, log_prob, value = self.step(state)
        self._ppo.store_transition(state, action, reward, log_prob, value, done)

        if done or (self._step_count % self._update_freq == 0):
            self._ppo.update(last_value=0.0 if done else value)

    def update(self, last_value: float = 0.0) -> Dict[str, float]:
        return self._ppo.update(last_value=last_value)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_steps": self._step_count,
            "total_reward": round(self._total_reward, 2),
            "mean_reward": round(np.mean(list(self._reward_history)), 4) if self._reward_history else 0.0,
            "action_distribution": dict(self._action_counts),
        }

    def compute_reward(self, utility_before: float, utility_after: float,
                        action_idx: int, action_success: bool = True) -> float:
        """计算元策略奖励

        奖励设计:
          + 效用提升 → 正向奖励
          - 效用下降 → 负向奖励
          + 成功执行 → 小奖励
          - 失败 → 惩罚
          + no_op 好方向 → 小正奖励 (保持稳定)
        """
        delta = utility_after - utility_before
        reward = delta * 0.5

        if action_success:
            reward += 0.05
        else:
            reward -= 0.5

        if action_idx == 0:
            reward += 0.02

        return float(reward)
