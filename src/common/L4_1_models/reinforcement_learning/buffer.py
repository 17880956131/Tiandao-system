# -*- coding: utf-8 -*-
"""经验回放缓冲区模块 - Replay Buffer + PER + Offline RL

支持:
  1. 基础经验回放 (ReplayBuffer)
  2. 优先经验回放 (PrioritizedReplayBuffer) — TD-error 加权采样
  3. 离线数据集 (OfflineDataset) — 静态数据集，用于离线 RL
  4. N-Step 回报缓冲 (NStepBuffer) — 多步回报
"""

from __future__ import annotations

import numpy as np
from collections import deque
import random
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.reinforcement.experience_types import Experience


class ReplayBuffer(BaseModule):
    """基础经验回放缓冲区"""

    def __init__(self, capacity: int = 10000):
        super().__init__()
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """存储经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """随机采样一批经验"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer(BaseModule):
    """优先经验回放 (Prioritized Experience Replay, PER)

    基于 TD-error 的优先级采样:
      - 高 TD-error 的经验被采样概率更高
      - 使用重要性采样权重修正偏差
      - SumTree 高效采样 (这里用简化版)
    """

    def __init__(self, capacity: int = 100000, alpha: float = 0.6,
                 beta: float = 0.4, beta_increment: float = 0.001,
                 epsilon: float = 1e-6, max_priority: float = 1.0):
        super().__init__()
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        self.max_priority = max_priority

        self.buffer: deque = deque(maxlen=capacity)
        self.priorities: deque = deque(maxlen=capacity)
        self._pos = 0

    def push(self, state, action, reward, next_state, done,
             priority: Optional[float] = None):
        """存储经验，新经验默认最高优先级"""
        if priority is None:
            priority = self.max_priority
        self.buffer.append((state, action, reward, next_state, done))
        self.priorities.append(priority)

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """更新指定索引经验的优先级"""
        for idx, td in zip(indices, td_errors):
            if 0 <= idx < len(self.priorities):
                p = (abs(float(td)) + self.epsilon) ** self.alpha
                self.priorities[idx] = min(p, self.max_priority)
                self.max_priority = max(self.max_priority, p)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                               np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """优先级采样

        Returns:
            (states, actions, rewards, next_states, dones, weights, indices)
        """
        n = len(self.buffer)
        if n == 0:
            raise ValueError("Buffer is empty")

        batch_size = min(batch_size, n)

        priorities_array = np.array(list(self.priorities), dtype=np.float32)
        probs = priorities_array / np.sum(priorities_array)

        indices = np.random.choice(n, size=batch_size, replace=False, p=probs)

        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []

        for idx in indices:
            s, a, r, ns, d = self.buffer[idx]
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(d)

        weights = (n * probs[indices]) ** (-self.beta)
        weights = weights / np.max(weights)

        self.beta = min(1.0, self.beta + self.beta_increment)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            weights,
            indices,
        )

    def __len__(self):
        return len(self.buffer)


class NStepBuffer(BaseModule):
    """N-Step 回报缓冲区

    收集 n 步经验后，计算 n 步回报并送入主缓冲区。
    减少方差的同时加速学习。
    """

    def __init__(self, n_step: int = 3, gamma: float = 0.99,
                 main_buffer: Optional[ReplayBuffer] = None,
                 capacity: int = 100000):
        super().__init__()
        self.n_step = n_step
        self.gamma = gamma
        self.main_buffer = main_buffer or ReplayBuffer(capacity)
        self.n_buffer: deque = deque(maxlen=n_step)

    def push(self, state, action, reward, next_state, done):
        """存储一步经验，满 n 步后计算 n 步回报"""
        self.n_buffer.append((state, action, reward, next_state, done))

        if done:
            while len(self.n_buffer) > 0:
                self._compute_and_push_nstep()
            return

        if len(self.n_buffer) == self.n_step:
            self._compute_and_push_nstep()

    def _compute_and_push_nstep(self):
        """计算并压入一条 n 步回报经验"""
        if len(self.n_buffer) == 0:
            return

        s0, a0, _, _, _ = self.n_buffer[0]

        n_step_reward = 0.0
        final_state = None
        final_done = False
        n = len(self.n_buffer)

        for i in range(n):
            _, _, r, ns, d = self.n_buffer[i]
            n_step_reward += (self.gamma ** i) * r
            if d:
                final_state = ns
                final_done = True
                break
            final_state = ns
            final_done = d

        self.main_buffer.push(s0, a0, n_step_reward, final_state, final_done)
        self.n_buffer.popleft()

    def sample(self, batch_size: int):
        """从主缓冲区采样"""
        return self.main_buffer.sample(batch_size)

    def __len__(self):
        return len(self.main_buffer)


class OfflineDataset(BaseModule):
    """离线数据集 — 用于离线强化学习 (Offline RL)

    支持:
      - 从静态数据集加载
      - 数据集统计 (回报分布、状态覆盖等)
      - 行为克隆初始化
      - 保守 Q-learning (CQL) 风格的数据集采样
    """

    def __init__(self, capacity: int = 1000000):
        super().__init__()
        self.capacity = capacity
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.next_states: List[np.ndarray] = []
        self.dones: List[bool] = []
        self._stats_computed = False
        self._stats: Dict[str, Any] = {}

    def add(self, state, action, reward, next_state, done):
        """添加一条经验"""
        if len(self.states) >= self.capacity:
            idx = random.randint(0, len(self.states) - 1)
            self.states[idx] = state
            self.actions[idx] = action
            self.rewards[idx] = reward
            self.next_states[idx] = next_state
            self.dones[idx] = done
        else:
            self.states.append(state)
            self.actions.append(action)
            self.rewards.append(reward)
            self.next_states.append(next_state)
            self.dones.append(done)
        self._stats_computed = False

    def add_batch(self, states, actions, rewards, next_states, dones):
        """批量添加"""
        for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
            self.add(s, a, r, ns, d)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                                np.ndarray, np.ndarray]:
        """随机采样一批"""
        n = len(self.states)
        batch_size = min(batch_size, n)
        indices = np.random.choice(n, size=batch_size, replace=False)

        states_batch = np.array([self.states[i] for i in indices])
        actions_batch = np.array([self.actions[i] for i in indices])
        rewards_batch = np.array([self.rewards[i] for i in indices])
        next_states_batch = np.array([self.next_states[i] for i in indices])
        dones_batch = np.array([self.dones[i] for i in indices])

        return states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch

    def compute_stats(self) -> Dict[str, Any]:
        """计算数据集统计信息"""
        if self._stats_computed:
            return self._stats

        rewards_arr = np.array(self.rewards)
        dones_arr = np.array(self.dones)

        episode_returns = []
        current_return = 0.0
        for r, d in zip(self.rewards, self.dones):
            current_return += r
            if d:
                episode_returns.append(current_return)
                current_return = 0.0

        if not episode_returns and len(self.rewards) > 0:
            episode_returns.append(current_return)

        self._stats = {
            'n_transitions': len(self.states),
            'n_episodes': len(episode_returns),
            'mean_return': float(np.mean(episode_returns)) if episode_returns else 0.0,
            'std_return': float(np.std(episode_returns)) if episode_returns else 0.0,
            'max_return': float(np.max(episode_returns)) if episode_returns else 0.0,
            'min_return': float(np.min(episode_returns)) if episode_returns else 0.0,
            'mean_reward': float(np.mean(rewards_arr)),
            'std_reward': float(np.std(rewards_arr)),
            'fraction_positive': float(np.mean(rewards_arr > 0)),
            'fraction_done': float(np.mean(dones_arr)),
        }
        self._stats_computed = True
        return self._stats

    def behavior_cloning_loss(self, policy_network, batch_size: int = 64) -> float:
        """行为克隆损失估计 (采样估计)

        用数据集训练策略网络的监督损失。
        """
        if len(self.states) == 0:
            return 0.0

        states, actions, _, _, _ = self.sample(batch_size)
        total_loss = 0.0

        for s, a in zip(states, actions):
            if hasattr(policy_network, 'forward'):
                probs, _, _ = policy_network.forward(s)
            elif hasattr(policy_network, '_forward'):
                logits, _ = policy_network._forward(s)
                e = np.exp(logits - np.max(logits))
                probs = e / np.sum(e)
            else:
                return 0.0
            total_loss += -np.log(probs[a] + 1e-8)

        return total_loss / len(states)

    def to_replay_buffer(self) -> ReplayBuffer:
        """转换为标准 ReplayBuffer"""
        buf = ReplayBuffer(capacity=max(len(self.states), 10000))
        for s, a, r, ns, d in zip(self.states, self.actions, self.rewards,
                                   self.next_states, self.dones):
            buf.push(s, a, r, ns, d)
        return buf

    def __len__(self):
        return len(self.states)


class ReservoirBuffer(BaseModule):
    """蓄水池采样缓冲区 — 数据流采样

    对于流式数据，保证每个样本被保留的概率相等。
    适合在线学习中维护代表性样本集。
    """

    def __init__(self, capacity: int = 10000):
        super().__init__()
        self.capacity = capacity
        self.buffer: List[Tuple] = []
        self._count = 0

    def push(self, state, action, reward, next_state, done):
        """蓄水池采样加入"""
        self._count += 1
        item = (state, action, reward, next_state, done)

        if len(self.buffer) < self.capacity:
            self.buffer.append(item)
        else:
            j = random.randint(0, self._count - 1)
            if j < self.capacity:
                self.buffer[j] = item

    def sample(self, batch_size: int):
        """随机采样"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def __len__(self):
        return len(self.buffer)
