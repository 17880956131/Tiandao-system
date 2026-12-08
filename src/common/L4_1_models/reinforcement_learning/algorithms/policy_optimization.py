# -*- coding: utf-8 -*-
"""策略梯度优化算法 - PPO + A2C + Actor-Critic

基于 numpy 实现的策略梯度算法族，与天道系统 BaseModule 兼容。
支持离散动作空间，提供 PPO-Clip、A2C、Advantage Actor-Critic 等算法。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import logging
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L1_0_definitions.types.reinforcement.ppo_config_types import PPOConfig

logger = logging.getLogger("PPOAgent")


@dataclass
class RolloutBuffer:
    """On-policy 滚动缓冲区"""
    states: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()

    def __len__(self) -> int:
        return len(self.states)


class ActorCriticNetwork(BaseModule):
    """Actor-Critic 共享骨干网络 (numpy 实现)

    结构:
      state → shared_encoder → [actor_head → action_probs]
                            → [critic_head → value]
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = 128, value_hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.value_hidden_dim = value_hidden_dim
        self._build_network()

    def _build_network(self):
        s, h, a = self.state_dim, self.hidden_dim, self.action_dim
        vh = self.value_hidden_dim

        scale_s_h = np.sqrt(2.0 / (s + h))
        scale_h_a = np.sqrt(2.0 / (h + a))
        scale_h_v = np.sqrt(2.0 / (h + vh))
        scale_vh_1 = np.sqrt(2.0 / (vh + 1))

        self.W_shared = np.random.randn(s, h).astype(np.float32) * scale_s_h
        self.b_shared = np.zeros(h, dtype=np.float32)

        self.W_actor = np.random.randn(h, a).astype(np.float32) * scale_h_a
        self.b_actor = np.zeros(a, dtype=np.float32)

        self.W_critic_h = np.random.randn(h, vh).astype(np.float32) * scale_h_v
        self.b_critic_h = np.zeros(vh, dtype=np.float32)
        self.W_critic = np.random.randn(vh, 1).astype(np.float32) * scale_vh_1
        self.b_critic = np.zeros(1, dtype=np.float32)

    def _preprocess_state(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def forward(self, state: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        """前向传播 → (action_probs, value, shared_hidden)"""
        x = self._preprocess_state(state)
        h_shared = np.maximum(np.dot(x, self.W_shared) + self.b_shared, 0)

        logits = np.dot(h_shared, self.W_actor) + self.b_actor
        probs = self._softmax(logits)

        h_critic = np.maximum(np.dot(h_shared, self.W_critic_h) + self.b_critic_h, 0)
        value = float(np.dot(h_critic, self.W_critic) + self.b_critic)

        return probs, value, h_shared

    def get_action_and_log_prob(self, state: np.ndarray
                                ) -> Tuple[int, float, float, np.ndarray]:
        """采样动作，返回 (action, log_prob, value, h_shared)"""
        probs, value, h_shared = self.forward(state)
        action = int(np.random.choice(self.action_dim, p=probs))
        log_prob = float(np.log(probs[action] + 1e-8))
        return action, log_prob, value, h_shared

    def get_log_prob_entropy_value(self, state: np.ndarray, action: int
                                   ) -> Tuple[float, float, float]:
        """计算给定状态-动作的 log_prob、熵、价值"""
        probs, value, _ = self.forward(state)
        log_prob = float(np.log(probs[action] + 1e-8))
        entropy = float(-np.sum(probs * np.log(probs + 1e-8)))
        return log_prob, entropy, value

    def get_params(self) -> Dict[str, np.ndarray]:
        return {
            'W_shared': self.W_shared, 'b_shared': self.b_shared,
            'W_actor': self.W_actor, 'b_actor': self.b_actor,
            'W_critic_h': self.W_critic_h, 'b_critic_h': self.b_critic_h,
            'W_critic': self.W_critic, 'b_critic': self.b_critic,
        }

    def set_params(self, params: Dict[str, np.ndarray]):
        for k, v in params.items():
            if hasattr(self, k):
                setattr(self, k, v.astype(np.float32))


class PPOAgent(nn.Module, BaseModule):
    """PPO-Clip 算法 (Proximal Policy Optimization)

    核心改进点:
      1. Clipped Surrogate Objective — 限制策略更新幅度
      2. GAE (Generalized Advantage Estimation) — 低方差优势估计
      3. 价值函数联合训练 — 共享骨干网络
      4. 熵正则化 — 鼓励探索
      5. KL 早停 — 防止策略漂移过大
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'shared_encoder',
                'type': 'Linear',
                'args': {'in_features': '${state_dim}', 'out_features': '${hidden_dim}'}
            },
            {
                'name': 'actor_head',
                'type': 'Linear',
                'args': {'in_features': '${hidden_dim}', 'out_features': '${action_dim}'}
            },
            {
                'name': 'critic_hidden',
                'type': 'Linear',
                'args': {'in_features': '${hidden_dim}', 'out_features': '${value_hidden_dim}'}
            },
            {
                'name': 'critic_head',
                'type': 'Linear',
                'args': {'in_features': '${value_hidden_dim}', 'out_features': 1}
            },
        ]

    def __init__(self, state_dim: int, action_dim: int,
                 config: Optional[PPOConfig] = None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or PPOConfig()
        self.policy = ActorCriticNetwork(
            state_dim, action_dim,
            hidden_dim=self.config.hidden_dim,
            value_hidden_dim=self.config.value_hidden_dim,
        )
        self.old_policy = ActorCriticNetwork(
            state_dim, action_dim,
            hidden_dim=self.config.hidden_dim,
            value_hidden_dim=self.config.value_hidden_dim,
        )
        self._sync_old_policy()
        self.buffer = RolloutBuffer()
        self._step_count = 0
        self._kl_history: List[float] = []

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        context = {
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'hidden_dim': self.config.hidden_dim,
            'value_hidden_dim': self.config.value_hidden_dim,
        }
        ModuleBuilder.build_layers(self, layer_config, context=context)
        self._sync_policy_from_torch()
        self._sync_old_policy()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.shared_encoder(x))
        action_logits = self.actor_head(h)
        critic_h = torch.relu(self.critic_hidden(h))
        value = self.critic_head(critic_h)
        return action_logits, value

    # Phase 11: 自动训练接入
    _tiandao_meta = {
        "name": "ppo_agent",
        "trainable": True,
        "train_method": "train_sensory_step",
        "call_method": "forward",
        "call_interval": 1,
        "train_interval": 1,
    }

    def train_sensory_step(self, sensory: torch.Tensor,
                           reward: Optional[float] = None) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督桥接训练：训练 PPO 的 torch 参数（shared_encoder/actor_head/critic）。

        Phase 11 改进：接收真实 reward 信号（基于 ECI/dopamine/GWT），
        若未提供则回退到 mock reward（基于激活强度）。

        策略：
          1. forward(state) → (action_logits, value)
          2. value loss = MSE(value, reward) — 训练 critic
          3. policy entropy = -entropy(softmax(action_logits)) — 鼓励探索
        """
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        # 适配输入维度
        if sensory.shape[-1] < self.state_dim:
            pad = torch.zeros(sensory.shape[0], self.state_dim - sensory.shape[-1],
                              device=device)
            state_input = torch.cat([sensory, pad], dim=-1)
        else:
            state_input = sensory[:, :self.state_dim]

        action_logits, value = self.forward(state_input)

        # Phase 11: 优先使用真实 reward 信号，回退到 mock reward
        if reward is not None:
            target_reward = torch.full_like(value, float(reward))
        else:
            # mock reward：基于特征激活
            h = torch.relu(self.shared_encoder(state_input))
            target_reward = h.mean(dim=-1, keepdim=True).detach()
        value_loss = nn.functional.mse_loss(value, target_reward)

        # 策略熵正则（鼓励探索）
        policy_dist = torch.softmax(action_logits, dim=-1)
        entropy = -(policy_dist * torch.log(policy_dist + 1e-8)).sum(dim=-1).mean()
        policy_loss = -entropy * 0.01

        total_loss = value_loss + policy_loss

        return {
            "policy_loss": total_loss,
            "activation": action_logits,
        }

    def _sync_old_policy(self):
        params = self.policy.get_params()
        self.old_policy.set_params(params)

    def _sync_policy_from_torch(self):
        """将 torch 主干参数同步到 numpy self.policy（镜像，保证兼容读取一致性）"""
        with torch.no_grad():
            self.policy.set_params({
                'W_shared': self.shared_encoder.weight.detach().cpu().numpy().astype(np.float32),
                'b_shared': self.shared_encoder.bias.detach().cpu().numpy().astype(np.float32),
                'W_actor': self.actor_head.weight.detach().cpu().numpy().astype(np.float32),
                'b_actor': self.actor_head.bias.detach().cpu().numpy().astype(np.float32),
                'W_critic_h': self.critic_hidden.weight.detach().cpu().numpy().astype(np.float32),
                'b_critic_h': self.critic_hidden.bias.detach().cpu().numpy().astype(np.float32),
                'W_critic': self.critic_head.weight.detach().cpu().numpy().astype(np.float32),
                'b_critic': self.critic_head.bias.detach().cpu().numpy().astype(np.float32),
            })

    def _sync_torch_from_policy(self):
        """将 numpy self.policy 参数同步回 torch 主干（PPO 学习收益回流入推理）"""
        with torch.no_grad():
            p = self.policy
            self.shared_encoder.weight.copy_(torch.from_numpy(p.W_shared).float())
            self.shared_encoder.bias.copy_(torch.from_numpy(p.b_shared).float())
            self.actor_head.weight.copy_(torch.from_numpy(p.W_actor).float())
            self.actor_head.bias.copy_(torch.from_numpy(p.b_actor).float())
            self.critic_hidden.weight.copy_(torch.from_numpy(p.W_critic_h).float())
            self.critic_hidden.bias.copy_(torch.from_numpy(p.b_critic_h).float())
            self.critic_head.weight.copy_(torch.from_numpy(p.W_critic).float())
            self.critic_head.bias.copy_(torch.from_numpy(p.b_critic).float())

    def _forward_state(self, state: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """numpy 状态 → torch 主干 forward

        收口：推理路径复用可微主干，训练收益直接作用于 torch
        shared_encoder/actor_head/critic_head，而非独立的 numpy self.policy。
        """
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        device = next(self.parameters()).device
        state_t = torch.from_numpy(x).float().to(device).unsqueeze(0)
        with torch.no_grad():
            return self.forward(state_t)

    def get_action(self, state: np.ndarray) -> int:
        """选择动作 (训练模式: 带探索)"""
        logits, _ = self._forward_state(state)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().reshape(-1)
        return int(np.random.choice(self.action_dim, p=probs))

    def get_action_eval(self, state: np.ndarray) -> int:
        """选择动作 (评估模式: 贪心)"""
        logits, _ = self._forward_state(state)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().reshape(-1)
        return int(np.argmax(probs))

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         log_prob: float, value: float, done: bool):
        """存储一步 transition"""
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.rewards.append(reward)
        self.buffer.log_probs.append(log_prob)
        self.buffer.values.append(value)
        self.buffer.dones.append(done)

    def step(self, state: np.ndarray) -> Tuple[int, float, float]:
        """执行一步: 采样动作 + 存储 + 返回"""
        logits, value = self._forward_state(state)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().reshape(-1)
        action = int(np.random.choice(self.action_dim, p=probs))
        log_prob = float(np.log(probs[action] + 1e-8))
        value_float = float(value.detach().cpu().item())
        return action, log_prob, value_float

    def compute_gae(self, rewards: List[float], values: List[float],
                    dones: List[bool], last_value: float = 0.0
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算 GAE 优势估计和回报

        Args:
            rewards: 每步奖励
            values: 每步价值估计
            dones: 每步是否终止
            last_value: 最后一步的 bootstrap 值

        Returns:
            (advantages, returns)
        """
        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)

        gae = 0.0
        next_value = last_value
        for t in reversed(range(n)):
            mask = 0.0 if dones[t] else 1.0
            delta = rewards[t] + self.config.gamma * next_value * mask - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * mask * gae
            advantages[t] = gae
            next_value = values[t]
            returns[t] = advantages[t] + values[t]

        adv_mean = np.mean(advantages)
        adv_std = np.std(advantages) + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        return advantages, returns

    def update(self, last_value: float = 0.0) -> Dict[str, float]:
        """PPO 更新 — 使用收集的 rollout 数据

        Returns:
            训练指标字典 (policy_loss, value_loss, entropy, kl, approx_kl)
        """
        if len(self.buffer) == 0:
            return {}

        self._sync_policy_from_torch()
        states = np.array([self.policy._preprocess_state(s) for s in self.buffer.states])
        actions = np.array(self.buffer.actions, dtype=np.int32)
        old_log_probs = np.array(self.buffer.log_probs, dtype=np.float32)
        rewards = self.buffer.rewards
        values = self.buffer.values
        dones = self.buffer.dones

        advantages, returns = self.compute_gae(rewards, values, dones, last_value)

        n = len(states)
        batch_size = min(self.config.batch_size, n)
        indices = np.arange(n)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        n_updates = 0

        for epoch in range(self.config.n_epochs):
            np.random.shuffle(indices)

            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                if len(batch_idx) < 2:
                    continue

                policy_loss_sum = 0.0
                value_loss_sum = 0.0
                entropy_sum = 0.0
                kl_sum = 0.0

                for idx in batch_idx:
                    state = states[idx]
                    action = int(actions[idx])
                    old_logp = old_log_probs[idx]
                    adv = advantages[idx]
                    ret = returns[idx]

                    new_logp, entropy, value = self.policy.get_log_prob_entropy_value(
                        state, action)

                    ratio = np.exp(new_logp - old_logp)
                    surr1 = ratio * adv
                    surr2 = np.clip(ratio, 1.0 - self.config.clip_eps,
                                    1.0 + self.config.clip_eps) * adv
                    policy_loss = -np.minimum(surr1, surr2)

                    value_loss = 0.5 * (value - ret) ** 2

                    loss = (policy_loss
                            + self.config.vf_coef * value_loss
                            - self.config.ent_coef * entropy)

                    self._apply_gradient(state, action, adv, ret, ratio,
                                         new_logp, old_logp, entropy, value)

                    policy_loss_sum += float(policy_loss)
                    value_loss_sum += float(value_loss)
                    entropy_sum += float(entropy)
                    kl_sum += float(old_logp - new_logp)

                bs = len(batch_idx)
                total_policy_loss += policy_loss_sum / bs
                total_value_loss += value_loss_sum / bs
                total_entropy += entropy_sum / bs
                total_kl += kl_sum / bs
                n_updates += 1

            approx_kl = total_kl / max(n_updates, 1)
            if approx_kl > 0.02:
                break

        self._sync_torch_from_policy()
        self._sync_old_policy()
        self.buffer.clear()
        self._step_count += 1

        if n_updates > 0:
            self._kl_history.append(total_kl / n_updates)
            if len(self._kl_history) > 100:
                self._kl_history.pop(0)

        return {
            'policy_loss': total_policy_loss / max(n_updates, 1),
            'value_loss': total_value_loss / max(n_updates, 1),
            'entropy': total_entropy / max(n_updates, 1),
            'approx_kl': total_kl / max(n_updates, 1),
            'n_updates': n_updates,
        }

    def _apply_gradient(self, state: np.ndarray, action: int, advantage: float,
                        return_: float, ratio: float, new_logp: float,
                        old_logp: float, entropy: float, value: float):
        """手动计算梯度并更新 (numpy SGD 实现)

        使用数值稳定性更好的链式法则实现 Actor-Critic 反向传播。
        """
        lr = self.config.lr
        cfg = self.config

        x = state.astype(np.float32)
        h_shared = np.maximum(np.dot(x, self.policy.W_shared) + self.policy.b_shared, 0)

        logits = np.dot(h_shared, self.policy.W_actor) + self.policy.b_actor
        probs = self.policy._softmax(logits)

        h_critic = np.maximum(
            np.dot(h_shared, self.policy.W_critic_h) + self.policy.b_critic_h, 0)

        clipped_ratio = np.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
        surr1 = ratio * advantage
        surr2 = clipped_ratio * advantage
        policy_obj = np.minimum(surr1, surr2)

        d_logits = np.zeros(self.action_dim, dtype=np.float32)
        d_logits[action] = (1.0 if ratio == clipped_ratio else 0.0) * (
            -1.0 * (1.0 if surr1 < surr2 else 0.0) * advantage
        ) / max(probs[action], 1e-8)

        d_logits += -cfg.ent_coef * (-(np.log(probs + 1e-8) + 1.0))

        d_logits -= np.sum(d_logits * probs)
        d_logits *= probs

        d_W_actor = np.outer(h_shared, d_logits)
        d_b_actor = d_logits

        d_h_shared_from_actor = np.dot(d_logits, self.policy.W_actor.T)

        value_error = value - return_
        d_value = cfg.vf_coef * value_error

        d_h_critic = d_value * self.policy.W_critic.flatten()
        d_h_critic = d_h_critic * (h_critic > 0).astype(np.float32)
        d_W_critic_h = np.outer(h_shared, d_h_critic)
        d_b_critic_h = d_h_critic
        d_W_critic = (d_value * h_critic).reshape(-1, 1)
        d_b_critic = np.array([d_value], dtype=np.float32)

        d_h_shared_from_critic = np.dot(d_h_critic, self.policy.W_critic_h.T)

        d_h_shared = d_h_shared_from_actor + d_h_shared_from_critic
        d_h_shared = d_h_shared * (h_shared > 0).astype(np.float32)

        d_W_shared = np.outer(x, d_h_shared)
        d_b_shared = d_h_shared

        grad_norm = np.sqrt(
            np.sum(d_W_shared ** 2) + np.sum(d_b_shared ** 2) +
            np.sum(d_W_actor ** 2) + np.sum(d_b_actor ** 2) +
            np.sum(d_W_critic_h ** 2) + np.sum(d_b_critic_h ** 2) +
            np.sum(d_W_critic ** 2) + np.sum(d_b_critic ** 2)
        )
        if grad_norm > cfg.max_grad_norm and grad_norm > 1e-8:
            scale = cfg.max_grad_norm / grad_norm
            d_W_shared *= scale; d_b_shared *= scale
            d_W_actor *= scale; d_b_actor *= scale
            d_W_critic_h *= scale; d_b_critic_h *= scale
            d_W_critic *= scale; d_b_critic *= scale

        self.policy.W_shared -= lr * d_W_shared
        self.policy.b_shared -= lr * d_b_shared
        self.policy.W_actor -= lr * d_W_actor
        self.policy.b_actor -= lr * d_b_actor
        self.policy.W_critic_h -= lr * d_W_critic_h
        self.policy.b_critic_h -= lr * d_b_critic_h
        self.policy.W_critic -= lr * d_W_critic
        self.policy.b_critic -= lr * d_b_critic

