# -*- coding: utf-8 -*-
"""分层强化学习 - Hierarchical Reinforcement Learning

选项框架 (Options Framework) 实现:
  - Option: 一个子策略 + 起始条件 + 终止条件
  - 高层策略: 选择执行哪个 option
  - 低层策略: option 内部的动作策略
  - 子目标发现: 基于状态聚类自动发现子目标
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L1_0_definitions.types.reinforcement.hierarchical_rl_types import Option, Subgoal

logger = logging.getLogger("SubgoalDiscovery")


class SubgoalDiscovery(nn.Module, BaseModule):
    """子目标发现 — 基于状态聚类和访问频率

    自动从经验中发现有价值的子目标状态:
      1. 收集高访问频率的状态（瓶颈状态）
      2. 使用 K-Means 聚类发现状态簇中心
      3. 基于成功轨迹的转折点识别子目标
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'activation',
                'type': 'ReLU',
                'args': {}
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, state_dim: int, n_subgoals: int = 5,
                 cluster_threshold: float = 0.5,
                 min_visits: int = 10,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='SubgoalDiscovery')

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = state_dim
        hidden_dim = state_dim * 2
        output_dim = state_dim
        context = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.state_dim = state_dim
        self.n_subgoals = n_subgoals
        self.cluster_threshold = cluster_threshold
        self.min_visits = min_visits
        self.subgoals: List[Subgoal] = []
        self._state_buffer: List[np.ndarray] = []
        self._visit_counts: Dict[int, int] = defaultdict(int)
        self._hash_matrix = np.random.randn(state_dim, 16).astype(np.float32)

    def _hash_state(self, state: np.ndarray) -> int:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        proj = np.dot(x, self._hash_matrix)
        bits = (proj > 0).astype(np.int32)
        h = 0
        for i, b in enumerate(bits):
            h |= (int(b) << i)
        return h

    def _preprocess(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def observe_state(self, state: np.ndarray):
        """观察一个状态"""
        s = self._preprocess(state)
        self._state_buffer.append(s)
        h = self._hash_state(state)
        self._visit_counts[h] += 1

        if len(self._state_buffer) > 10000:
            self._state_buffer = self._state_buffer[-5000:]

    def discover_subgoals(self) -> List[Subgoal]:
        """发现子目标 (简化 K-Means + 频率筛选)"""
        if len(self._state_buffer) < self.n_subgoals * 10:
            return self.subgoals

        states = np.array(self._state_buffer)

        high_visit_states = []
        for s in self._state_buffer:
            h = self._hash_state(s)
            if self._visit_counts[h] >= self.min_visits:
                high_visit_states.append(s)

        if len(high_visit_states) < self.n_subgoals:
            candidate_states = states
        else:
            candidate_states = np.array(high_visit_states)

        n_clusters = min(self.n_subgoals, len(candidate_states))

        indices = np.random.choice(len(candidate_states), size=n_clusters, replace=False)
        centroids = candidate_states[indices].copy()

        for _ in range(10):
            distances = np.zeros((len(candidate_states), n_clusters))
            for i in range(n_clusters):
                diff = candidate_states - centroids[i:i + 1]
                distances[:, i] = np.sum(diff ** 2, axis=1)

            assignments = np.argmin(distances, axis=1)

            for k in range(n_clusters):
                mask = assignments == k
                if np.sum(mask) > 0:
                    centroids[k] = np.mean(candidate_states[mask], axis=0)

        self.subgoals = []
        for i, c in enumerate(centroids):
            sg = Subgoal(
                state=c,
                name=f"subgoal_{i}",
                reward=1.0,
                visit_count=0,
            )
            self.subgoals.append(sg)

        return self.subgoals

    def get_nearest_subgoal(self, state: np.ndarray) -> Tuple[Optional[Subgoal], float]:
        """找到最近的子目标"""
        if not self.subgoals:
            return None, float('inf')

        s = self._preprocess(state)
        best_sg = None
        best_dist = float('inf')

        for sg in self.subgoals:
            dist = np.sqrt(np.sum((s - sg.state) ** 2))
            if dist < best_dist:
                best_dist = dist
                best_sg = sg

        return best_sg, best_dist

    def reward_for_subgoal(self, state: np.ndarray, threshold: float = 0.5) -> float:
        """如果到达了子目标附近，返回奖励"""
        sg, dist = self.get_nearest_subgoal(state)
        if sg is not None and dist < threshold:
            sg.visit_count += 1
            return sg.reward
        return 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用动态构建的层进行简单的前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            输出张量 [batch_size, output_dim]
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x


class OptionController(BaseModule):
    """选项控制器 — 高层策略选择 option，低层策略执行

    采用选项框架 (Sutton et al., 1999):
      π_ω(s): 高层策略，选择 option ω
      π_ω(a|s): option ω 内部的低层策略
      β_ω(s): option ω 的终止概率
    """

    def __init__(self, state_dim: int, action_dim: int, n_options: int = 4,
                 option_hidden_dim: int = 64,
                 controller_hidden_dim: int = 128,
                 lr: float = 0.001, gamma: float = 0.99):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_options = n_options
        self.lr = lr
        self.gamma = gamma

        self.controller = self._build_network(state_dim, n_options, controller_hidden_dim)

        self.options: List[Dict[str, Any]] = []
        for i in range(n_options):
            self.options.append({
                'name': f"option_{i}",
                'W1': np.random.randn(state_dim, option_hidden_dim).astype(np.float32) * np.sqrt(2.0 / (state_dim + option_hidden_dim)),
                'b1': np.zeros(option_hidden_dim, dtype=np.float32),
                'W2': np.random.randn(option_hidden_dim, action_dim).astype(np.float32) * np.sqrt(2.0 / (option_hidden_dim + action_dim)),
                'b2': np.zeros(action_dim, dtype=np.float32),
                'termination_bias': np.log(0.1 / 0.9),
            })

        self.current_option: Optional[int] = None
        self.option_step_count = 0

        self.option_rewards: List[float] = []
        self.option_states: List[np.ndarray] = []
        self.option_options: List[int] = []

    def _build_network(self, in_dim: int, out_dim: int, hidden_dim: int) -> Dict[str, np.ndarray]:
        scale_in_h = np.sqrt(2.0 / (in_dim + hidden_dim))
        scale_h_out = np.sqrt(2.0 / (hidden_dim + out_dim))
        return {
            'W1': np.random.randn(in_dim, hidden_dim).astype(np.float32) * scale_in_h,
            'b1': np.zeros(hidden_dim, dtype=np.float32),
            'W2': np.random.randn(hidden_dim, out_dim).astype(np.float32) * scale_h_out,
            'b2': np.zeros(out_dim, dtype=np.float32),
        }

    def _preprocess(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def _forward_option(self, option_idx: int, state: np.ndarray) -> np.ndarray:
        opt = self.options[option_idx]
        s = self._preprocess(state)
        h = np.maximum(np.dot(s, opt['W1']) + opt['b1'], 0)
        logits = np.dot(h, opt['W2']) + opt['b2']
        return self._softmax(logits)

    def _forward_controller(self, state: np.ndarray) -> np.ndarray:
        s = self._preprocess(state)
        h = np.maximum(np.dot(s, self.controller['W1']) + self.controller['b1'], 0)
        logits = np.dot(h, self.controller['W2']) + self.controller['b2']
        return self._softmax(logits)

    def _termination_prob(self, option_idx: int, state: np.ndarray) -> float:
        opt = self.options[option_idx]
        s = self._preprocess(state)
        h = np.maximum(np.dot(s, opt['W1']) + opt['b1'], 0)
        beta_logit = np.mean(h) + opt['termination_bias']
        return float(1.0 / (1.0 + np.exp(-beta_logit)))

    def select_option(self, state: np.ndarray) -> int:
        """高层策略选择 option"""
        probs = self._forward_controller(state)
        return int(np.random.choice(self.n_options, p=probs))

    def get_action(self, state: np.ndarray) -> int:
        """获取动作 — 选择/延续 option，option 内选择动作"""
        if self.current_option is not None:
            beta = self._termination_prob(self.current_option, state)
            if np.random.random() < beta:
                self.current_option = None

        if self.current_option is None:
            self.current_option = self.select_option(state)
            self.option_step_count = 0

        action_probs = self._forward_option(self.current_option, state)
        action = int(np.random.choice(self.action_dim, p=action_probs))

        self.option_step_count += 1
        return action

    def observe(self, state: np.ndarray, action: int, reward: float,
                next_state: np.ndarray, done: bool):
        """观察 transition 并更新"""
        if self.current_option is None:
            return

        self.option_rewards.append(reward)
        self.option_states.append(self._preprocess(state))
        self.option_options.append(self.current_option)

        if done:
            self._update_episode()
            self.current_option = None

    def _update_episode(self):
        """回合结束后更新"""
        if not self.option_rewards:
            return

        returns = np.zeros(len(self.option_rewards), dtype=np.float32)
        g = 0.0
        for t in reversed(range(len(self.option_rewards))):
            g = self.option_rewards[t] + self.gamma * g
            returns[t] = g

        self._update_controller(returns)
        self._update_options(returns)

        self.option_rewards.clear()
        self.option_states.clear()
        self.option_options.clear()

    def _update_controller(self, returns: np.ndarray):
        """更新高层策略 (策略梯度)"""
        n = len(self.option_states)
        for t in range(n):
            s = self.option_states[t]
            opt_idx = self.option_options[t]
            ret = returns[t]

            h = np.maximum(np.dot(s, self.controller['W1']) + self.controller['b1'], 0)
            logits = np.dot(h, self.controller['W2']) + self.controller['b2']
            probs = self._softmax(logits)

            d_logits = -probs.copy()
            d_logits[opt_idx] += 1.0
            d_logits *= ret

            d_W2 = np.outer(h, d_logits)
            d_b2 = d_logits
            d_h = np.dot(d_logits, self.controller['W2'].T)
            d_h = d_h * (h > 0).astype(np.float32)
            d_W1 = np.outer(s, d_h)
            d_b1 = d_h

            self.controller['W1'] += self.lr * d_W1
            self.controller['b1'] += self.lr * d_b1
            self.controller['W2'] += self.lr * d_W2
            self.controller['b2'] += self.lr * d_b2

    def _update_options(self, returns: np.ndarray):
        """更新低层 option 策略"""
        n = len(self.option_states)
        for t in range(n):
            s = self.option_states[t]
            opt_idx = self.option_options[t]
            ret = returns[t]
            opt = self.options[opt_idx]

            h = np.maximum(np.dot(s, opt['W1']) + opt['b1'], 0)
            logits = np.dot(h, opt['W2']) + opt['b2']
            probs = self._softmax(logits)

            action = np.random.choice(self.action_dim, p=probs)

            d_logits = -probs.copy()
            d_logits[action] += 1.0
            d_logits *= ret

            d_W2 = np.outer(h, d_logits)
            d_b2 = d_logits
            d_h = np.dot(d_logits, opt['W2'].T)
            d_h = d_h * (h > 0).astype(np.float32)
            d_W1 = np.outer(s, d_h)
            d_b1 = d_h

            opt['W1'] += self.lr * 0.5 * d_W1
            opt['b1'] += self.lr * 0.5 * d_b1
            opt['W2'] += self.lr * 0.5 * d_W2
            opt['b2'] += self.lr * 0.5 * d_b2
