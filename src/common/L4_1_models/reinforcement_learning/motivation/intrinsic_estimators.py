# -*- coding: utf-8 -*-
"""内在动机奖励估计器 - CountBased + Empowerment + InformationGain

三个内在动机估计器:
  1. CountBasedExploration - 基于状态访问频率的内在奖励
  2. EmpowermentEstimator - 度量动作对未来状态的可控程度
  3. InformationGainEstimator - 基于模型参数变化的内在奖励
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional
from collections import defaultdict

from common.L3_0_base import BaseModule


class CountBasedExploration(BaseModule):
    """计数基探索 — 基于状态访问频率的内在奖励

    使用 SimHash 近似计数，避免存储所有状态。
    """

    def __init__(self, state_dim: int, hash_bits: int = 32,
                 epsilon: float = 0.001):
        super().__init__()
        self.state_dim = state_dim
        self.hash_bits = hash_bits
        self.epsilon = epsilon
        self.counts: Dict[int, int] = defaultdict(int)
        self._hash_matrix = np.random.randn(state_dim, hash_bits).astype(np.float32)

    def _hash_state(self, state: np.ndarray) -> int:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        proj = np.dot(x, self._hash_matrix)
        bits = (proj > 0).astype(np.int32)
        hash_val = 0
        for i, b in enumerate(bits):
            hash_val |= (int(b) << i)
        return hash_val

    def visit(self, state: np.ndarray) -> int:
        """记录一次访问，返回访问计数"""
        h = self._hash_state(state)
        self.counts[h] += 1
        return self.counts[h]

    def get_count(self, state: np.ndarray) -> int:
        h = self._hash_state(state)
        return self.counts.get(h, 0)

    def reward(self, state: np.ndarray) -> float:
        """计数基奖励 = 1 / sqrt(N(s) + epsilon)"""
        n = self.get_count(state)
        return 1.0 / np.sqrt(n + self.epsilon)


class EmpowermentEstimator(BaseModule):
    """授权量估计 — 度量动作对未来状态的可控程度

    授权量 = I(S_{t+1}; A_t | S_t)，即给定当前状态下，
    动作与下一状态之间的互信息。
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = 128, n_samples: int = 10,
                 horizon: int = 3):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.n_samples = n_samples
        self.horizon = horizon
        self._build_transition()

    def _build_transition(self):
        s = self.state_dim
        a = self.action_dim
        h = self.hidden_dim

        scale_sa_h = np.sqrt(2.0 / (s + a + h))
        scale_h_s = np.sqrt(2.0 / (h + s))

        self.W_tr1 = np.random.randn(s + a, h).astype(np.float32) * scale_sa_h
        self.b_tr1 = np.zeros(h, dtype=np.float32)
        self.W_tr2 = np.random.randn(h, s).astype(np.float32) * scale_h_s
        self.b_tr2 = np.zeros(s, dtype=np.float32)

    def _preprocess(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def _action_onehot(self, action: int) -> np.ndarray:
        oh = np.zeros(self.action_dim, dtype=np.float32)
        oh[action] = 1.0
        return oh

    def _predict_next(self, state: np.ndarray, action: int) -> np.ndarray:
        s = self._preprocess(state)
        a = self._action_onehot(action)
        x = np.concatenate([s, a])
        h = np.maximum(np.dot(x, self.W_tr1) + self.b_tr1, 0)
        return np.dot(h, self.W_tr2) + self.b_tr2

    def estimate(self, state: np.ndarray) -> float:
        """估计授权量 (简化版: 不同动作导致的状态方差)"""
        s = self._preprocess(state)
        next_states = []

        for a in range(min(self.action_dim, self.n_samples)):
            ns = self._predict_next(s, a)
            next_states.append(ns)

        if len(next_states) < 2:
            return 0.0

        next_states = np.array(next_states)
        mean_state = np.mean(next_states, axis=0)
        variance = np.mean(np.var(next_states, axis=0))

        empowerment = float(np.log(1.0 + variance))
        return max(0.0, empowerment)


class InformationGainEstimator(BaseModule):
    """信息增益估计 — 基于模型参数变化的内在奖励

    度量观察到新数据后模型参数的 KL 散度变化。
    简化实现: 使用参数更新量的 L2 范数作为近似。
    """

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self._build_model()
        self._prev_params: Optional[Dict[str, np.ndarray]] = None

    def _build_model(self):
        s = self.state_dim
        h = self.hidden_dim
        a = self.action_dim

        scale_s_h = np.sqrt(2.0 / (s + h))
        scale_h_a = np.sqrt(2.0 / (h + a))

        self.W1 = np.random.randn(s, h).astype(np.float32) * scale_s_h
        self.b1 = np.zeros(h, dtype=np.float32)
        self.W2 = np.random.randn(h, a).astype(np.float32) * scale_h_a
        self.b2 = np.zeros(a, dtype=np.float32)

    def _preprocess(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32).flatten()
        if x.shape[0] < self.state_dim:
            x = np.pad(x, (0, self.state_dim - x.shape[0]))
        else:
            x = x[:self.state_dim]
        return x

    def _get_params(self) -> Dict[str, np.ndarray]:
        return {
            'W1': self.W1.copy(), 'b1': self.b1.copy(),
            'W2': self.W2.copy(), 'b2': self.b2.copy(),
        }

    def observe(self, state: np.ndarray, action: int, lr: float = 0.001) -> float:
        """观察一次 transition，返回信息增益估计"""
        if self._prev_params is None:
            self._prev_params = self._get_params()

        x = self._preprocess(state)
        h = np.maximum(np.dot(x, self.W1) + self.b1, 0)
        logits = np.dot(h, self.W2) + self.b2
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)

        d_logits = probs.copy()
        d_logits[action] -= 1.0

        d_W2 = np.outer(h, d_logits)
        d_b2 = d_logits
        d_h = np.dot(d_logits, self.W2.T) * (h > 0).astype(np.float32)
        d_W1 = np.outer(x, d_h)
        d_b1 = d_h

        self.W1 -= lr * d_W1
        self.b1 -= lr * d_b1
        self.W2 -= lr * d_W2
        self.b2 -= lr * d_b2

        info_gain = np.sqrt(
            np.sum((self.W1 - self._prev_params['W1']) ** 2) +
            np.sum((self.b1 - self._prev_params['b1']) ** 2) +
            np.sum((self.W2 - self._prev_params['W2']) ** 2) +
            np.sum((self.b2 - self._prev_params['b2']) ** 2)
        )

        self._prev_params = self._get_params()

        return float(info_gain)
