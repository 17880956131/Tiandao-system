# -*- coding: utf-8 -*-
"""
状态离散化器变体

- VectorQuantizedDiscretizer: VQ 聚类离散化（最常用）
- RandomProjectionDiscretizer: 随机投影哈希（轻量）
- EnergySpectrumDiscretizer: 基于能量谱的离散化（结合认知矩阵）
"""
import numpy as np
from typing import Any, Dict, Optional

from common.L3_0_base.base.predictor.base import BaseStateDiscretizer


class VectorQuantizedDiscretizer(BaseStateDiscretizer):
    """VQ 聚类离散化器 — 在线学习聚类中心

    整合了 L2/bridge.py 和 L4/integration.py 两套离散化器的最优实现。
    """

    def __init__(self, num_states: int = 256, embedding_dim: int = 64):
        super().__init__(num_states, embedding_dim)
        self.cluster_centers = np.random.randn(num_states, embedding_dim).astype(np.float32)
        norms = np.linalg.norm(self.cluster_centers, axis=1, keepdims=True)
        self.cluster_centers /= (norms + 1e-8)
        self.state_history: list = []
        self.distances: list = []
        self._update_count = 0

    def discretize(self, state_vector: np.ndarray,
                   context: Optional[Dict[str, Any]] = None) -> int:
        features = state_vector[:self.embedding_dim].astype(np.float32)
        if features.shape[0] < self.embedding_dim:
            features = np.pad(features, (0, self.embedding_dim - features.shape[0]))

        energy = None
        if context:
            energy = context.get('energy_spectrum')
            if energy is not None:
                energy = energy[:self.embedding_dim].astype(np.float32)
                if energy.shape[0] < self.embedding_dim:
                    energy = np.pad(energy, (0, self.embedding_dim - energy.shape[0]))
                features = features * 0.6 + energy * 0.4

        features /= (np.linalg.norm(features) + 1e-8)
        distances = np.linalg.norm(self.cluster_centers - features, axis=1)
        state = int(np.argmin(distances))
        self.state_history.append(state)
        self.distances.append(float(distances[state]))

        if len(self.state_history) > 10000:
            self.state_history = self.state_history[-5000:]
            self.distances = self.distances[-5000:]

        # 在线更新聚类中心
        self._online_update(state, features)
        return state

    def _online_update(self, state_id: int, features: np.ndarray):
        self._update_count += 1
        lr = 0.05 / (1 + self._update_count * 0.001)
        self.cluster_centers[state_id] = (
            (1 - lr) * self.cluster_centers[state_id] + lr * features
        )
        norm = np.linalg.norm(self.cluster_centers[state_id])
        if norm > 1e-8:
            self.cluster_centers[state_id] /= norm

    def get_state_confidence(self, state_id: int) -> float:
        if not self.distances:
            return 0.5
        recent = self.distances[-100:] if len(self.distances) >= 100 else self.distances
        avg_distance = float(np.mean(recent))
        confidence = 1.0 / (1.0 + avg_distance * 10.0)
        return float(np.clip(confidence, 0.0, 1.0))

    def reset(self):
        self.cluster_centers = np.random.randn(self.num_states, self.embedding_dim).astype(np.float32)
        norms = np.linalg.norm(self.cluster_centers, axis=1, keepdims=True)
        self.cluster_centers /= (norms + 1e-8)
        self.state_history.clear()
        self.distances.clear()
        self._update_count = 0


class RandomProjectionDiscretizer(BaseStateDiscretizer):
    """随机投影哈希离散化器 — 超轻量，无学习

    适用于需要快速离散化、不需要在线学习的场景。
    """

    def __init__(self, num_states: int = 256, embedding_dim: int = 64):
        super().__init__(num_states, embedding_dim)
        self.projection_matrix = np.random.randn(embedding_dim, 8).astype(np.float32) * 0.1

    def discretize(self, state_vector: np.ndarray,
                   context: Optional[Dict[str, Any]] = None) -> int:
        features = state_vector[:self.embedding_dim].astype(np.float32)
        if features.shape[0] < self.embedding_dim:
            features = np.pad(features, (0, self.embedding_dim - features.shape[0]))
        projected = features @ self.projection_matrix
        bits = (projected > 0).astype(int)
        state_id = 0
        for i, b in enumerate(bits):
            state_id = (state_id << 1) | int(b)
        return state_id % self.num_states

    def get_state_confidence(self, state_id: int) -> float:
        return 0.5
