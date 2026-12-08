# -*- coding: utf-8 -*-
"""A2C (Advantage Actor-Critic) 算法

简化版 on-policy 算法，每步更新，无 PPO 的 clipping 和多 epoch。
适合高吞吐、低延迟场景。
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional

from common.L3_0_base import BaseModule

from .policy_optimization import ActorCriticNetwork


class A2CAgent(BaseModule):
    """A2C (Advantage Actor-Critic) 算法

    简化版 on-policy 算法，每步更新，无 PPO 的 clipping 和多 epoch。
    适合高吞吐、低延迟场景。
    """

    def __init__(self, state_dim: int, action_dim: int,
                 learning_rate: float = 7e-4, gamma: float = 0.99,
                 ent_coef: float = 0.01, vf_coef: float = 0.5,
                 hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.policy = ActorCriticNetwork(state_dim, action_dim, hidden_dim=hidden_dim)
        self._last_value: Optional[float] = None

    def get_action(self, state: np.ndarray) -> int:
        action, log_prob, value, _ = self.policy.get_action_and_log_prob(state)
        self._last_value = value
        return action

    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool) -> Dict[str, float]:
        """单步 A2C 更新"""
        _, _, value = self.policy.get_log_prob_entropy_value(state, action)
        next_value = 0.0
        if not done:
            _, nv, _ = self.policy.forward(next_state)
            next_value = nv

        td_target = reward + self.gamma * next_value * (0.0 if done else 1.0)
        advantage = td_target - value

        log_prob, entropy, _ = self.policy.get_log_prob_entropy_value(state, action)

        policy_loss = -log_prob * advantage
        value_loss = 0.5 * (td_target - value) ** 2
        entropy_bonus = entropy

        total_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_bonus

        self._apply_single_step_grad(state, action, advantage, td_target)

        return {
            'policy_loss': float(policy_loss),
            'value_loss': float(value_loss),
            'entropy': float(entropy),
            'advantage': float(advantage),
        }

    def _apply_single_step_grad(self, state: np.ndarray, action: int,
                                 advantage: float, td_target: float):
        lr = self.lr
        x = self.policy._preprocess_state(state)

        h_shared = np.maximum(np.dot(x, self.policy.W_shared) + self.policy.b_shared, 0)
        logits = np.dot(h_shared, self.policy.W_actor) + self.policy.b_actor
        probs = self.policy._softmax(logits)
        h_critic = np.maximum(
            np.dot(h_shared, self.policy.W_critic_h) + self.policy.b_critic_h, 0)
        value = float(np.dot(h_critic, self.policy.W_critic) + self.policy.b_critic)

        d_logits = np.zeros(self.action_dim, dtype=np.float32)
        d_logits[action] = -1.0 / max(probs[action], 1e-8) * advantage
        d_logits += -self.ent_coef * (-(np.log(probs + 1e-8) + 1.0))
        d_logits -= np.sum(d_logits * probs)
        d_logits *= probs

        d_W_actor = np.outer(h_shared, d_logits)
        d_b_actor = d_logits
        d_h_shared_from_actor = np.dot(d_logits, self.policy.W_actor.T)

        value_error = value - td_target
        d_value = self.vf_coef * value_error
        d_h_critic = d_value * self.policy.W_critic.flatten()
        d_h_critic = d_h_critic * (h_critic > 0).astype(np.float32)
        d_W_critic_h = np.outer(h_shared, d_h_critic)
        d_b_critic_h = d_h_critic
        d_W_critic = (d_value * h_critic).reshape(-1, 1)
        d_b_critic = np.array([d_value], dtype=np.float32)

        d_h_shared_from_critic = np.dot(d_h_critic, self.policy.W_critic_h.T)
        d_h_shared = (d_h_shared_from_actor + d_h_shared_from_critic) * (h_shared > 0).astype(np.float32)
        d_W_shared = np.outer(x, d_h_shared)
        d_b_shared = d_h_shared

        self.policy.W_shared -= lr * d_W_shared
        self.policy.b_shared -= lr * d_b_shared
        self.policy.W_actor -= lr * d_W_actor
        self.policy.b_actor -= lr * d_b_actor
        self.policy.W_critic_h -= lr * d_W_critic_h
        self.policy.b_critic_h -= lr * d_b_critic_h
        self.policy.W_critic -= lr * d_W_critic
        self.policy.b_critic -= lr * d_b_critic
