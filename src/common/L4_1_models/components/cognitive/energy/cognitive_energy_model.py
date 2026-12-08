# -*- coding: utf-8 -*-
"""
能量模型组件 - 杨立昆世界模型核心组件

用能量函数衡量预测的合理性，允许输出多模态、处理不确定性。
能量越低表示预测越合理。
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple

from ..base_model import BaseCognitiveComponent


class EnergyModel(BaseCognitiveComponent):
    """能量模型 - 衡量预测的合理性

    核心思想（来自杨立昆）：
    - 用能量函数衡量 (state, action, next_state) 三元组的合理性
    - 能量越低表示预测越合理
    - 支持多模态预测：同一状态-动作可能有多个合理的下一状态
    - 可通过对比学习训练
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        hidden_dim: int = 512,
        energy_type: str = "squared_diff",
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.energy_type = energy_type
        self._config = config or {}

        self._energy_weights = None
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化能量网络权重"""
        self._energy_weights = {}

        input_dim = self._state_dim + self.action_dim + self._state_dim

        if self.energy_type == "mlp":
            self._energy_weights['fc1'] = np.random.randn(input_dim, self.hidden_dim) * 0.02
            self._energy_weights['fc2'] = np.random.randn(self.hidden_dim, self.hidden_dim) * 0.02
            self._energy_weights['fc3'] = np.random.randn(self.hidden_dim, 1) * 0.02
        elif self.energy_type == "contrastive":
            scale = 0.02
            hd = self.hidden_dim
            self._energy_weights['anchor_proj'] = (
                np.random.randn(input_dim, hd) * scale)
            self._energy_weights['positive_proj'] = (
                np.random.randn(input_dim, hd) * scale)
            self._energy_weights['negative_proj'] = (
                np.random.randn(input_dim, hd) * scale)

    def compute_energy(self, state: np.ndarray, action: np.ndarray,
                       next_state: np.ndarray) -> float:
        """计算能量值

        Args:
            state: 当前状态
            action: 执行的动作
            next_state: 预测的下一状态

        Returns:
            能量值（标量，越低越合理）
        """
        state = np.asarray(state)
        action = np.asarray(action)
        next_state = np.asarray(next_state)

        if state.ndim == 1:
            state = state[np.newaxis, ...]
        if action.ndim == 1:
            action = action[np.newaxis, ...]
        if next_state.ndim == 1:
            next_state = next_state[np.newaxis, ...]

        if self.energy_type == "squared_diff":
            diff = next_state - state
            energy = np.sum(diff ** 2) / diff.shape[-1]
        elif self.energy_type == "mlp":
            x = np.concatenate([state, action, next_state], axis=-1)
            h = np.tanh(x @ self._energy_weights['fc1'])
            h = np.tanh(h @ self._energy_weights['fc2'])
            energy = np.sum(h @ self._energy_weights['fc3']) / state.shape[0]
        elif self.energy_type == "physics_based":
            energy = self._physics_energy(state, action, next_state)
        else:
            diff = next_state - state
            energy = np.sum(diff ** 2) / diff.shape[-1]

        return float(energy)

    def _physics_energy(self, state: np.ndarray, action: np.ndarray,
                       next_state: np.ndarray) -> float:
        """基于物理的能量函数"""
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()
        next_state = np.asarray(next_state).flatten()

        if len(state) % 2 == 0:
            pos = state[:len(state) // 2]
            vel = state[len(state) // 2:]

            pred_pos = next_state[:len(next_state) // 2]
            next_state[len(next_state) // 2:]

            kinetic_energy = 0.5 * np.sum(vel ** 2)
            potential_diff = np.sum((pred_pos - pos) ** 2)

            action_cost = 0.01 * np.sum(action ** 2)

            energy = kinetic_energy + potential_diff + action_cost
        else:
            diff = next_state - state
            energy = np.sum(diff ** 2)

        return float(energy)

    def score(self, state: np.ndarray, action: np.ndarray,
              next_state: np.ndarray) -> float:
        """计算置信度分数（能量转换为0-1分数）

        Returns:
            置信度分数（越高越合理）
        """
        energy = self.compute_energy(state, action, next_state)
        score = np.exp(-energy)
        return float(score)

    def predict(self, state: np.ndarray, horizon: int = 1) -> np.ndarray:
        return np.asarray(state)

    def update(self, state: np.ndarray) -> None:
        pass


class EnergyBasedPrediction(BaseCognitiveComponent):
    """基于能量的预测器 - 结合物理引擎和能量模型

    输出不仅包含预测状态，还包含能量值，
    支持选择能量最低的最优预测。
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        energy_hidden_dim: int = 512,
        num_candidates: int = 5,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.action_dim = action_dim
        self.num_candidates = num_candidates

        self.energy_model = EnergyModel(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=energy_hidden_dim,
            energy_type="mlp"
        )

        self._transition_weights = None
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化状态转移权重"""
        self._transition_weights = np.random.randn(
            self._state_dim + self.action_dim,
            self._state_dim
        ) * 0.02

    def predict(self, state: np.ndarray, action: np.ndarray,
               return_energy: bool = True) -> np.ndarray:
        """预测下一状态（确定性）

        Args:
            state: 当前状态
            action: 动作
            return_energy: 是否返回能量

        Returns:
            预测的下一状态，或 (状态, 能量) 元组
        """
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()

        x = np.concatenate([state, action])
        next_state = x @ self._transition_weights

        if return_energy:
            energy = self.energy_model.compute_energy(state, action, next_state)
            return next_state, energy
        return next_state

    def predict_multi_modal(self, state: np.ndarray, action: np.ndarray,
                           num_samples: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """多模态预测 - 生成多个可能的下一状态

        Args:
            state: 当前状态
            action: 动作
            num_samples: 采样数量

        Returns:
            (候选状态数组, 对应能量数组)
        """
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()

        x = np.concatenate([state, action])
        base_prediction = x @ self._transition_weights

        noise_scale = 0.1
        candidates = []
        energies = []

        for _ in range(num_samples):
            noise = np.random.randn(*base_prediction.shape) * noise_scale
            candidate = base_prediction + noise

            energy = self.energy_model.compute_energy(state, action, candidate)
            candidates.append(candidate)
            energies.append(energy)

        return np.array(candidates), np.array(energies)

    def select_best(self, candidates: np.ndarray, energies: np.ndarray) -> Tuple[np.ndarray, float]:
        """选择能量最低的最佳预测

        Returns:
            (最佳状态, 对应能量)
        """
        best_idx = np.argmin(energies)
        return candidates[best_idx], energies[best_idx]

    def update(self, observation) -> None:
        if hasattr(observation, 'state') and hasattr(observation, 'action'):
            pred, _ = self.predict(observation.state, observation.action)
            if hasattr(observation, 'reward') and pred.shape == observation.state.shape:
                error = pred - observation.state
                grad = np.outer(
                    np.concatenate([observation.state, observation.action]),
                    error,
                )
                self._transition_weights -= 0.001 * grad


class ContrastiveEnergyLearning(BaseCognitiveComponent):
    """对比能量学习 - 用于训练能量模型

    核心思想：
    - 正样本：真实的 (state, action, next_state) 序列
    - 负样本：随机破坏的 next_state
    - 训练目标：正样本能量低，负样本能量高
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        hidden_dim: int = 512,
        margin: float = 1.0,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.margin = margin

        self.energy_positive = EnergyModel(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            energy_type="mlp"
        )

        self.energy_negative = EnergyModel(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            energy_type="mlp"
        )

    def compute_loss(self, state: np.ndarray, action: np.ndarray,
                    next_state_pos: np.ndarray, next_state_neg: np.ndarray) -> float:
        """计算对比损失

        Args:
            state: 当前状态
            action: 动作
            next_state_pos: 正样本（真实下一状态）
            next_state_neg: 负样本（破坏的下一状态）

        Returns:
            损失值
        """
        energy_pos = self.energy_positive.compute_energy(state, action, next_state_pos)
        energy_neg = self.energy_negative.compute_energy(state, action, next_state_neg)

        loss = max(0, energy_pos - energy_neg + self.margin)

        return float(loss)

    def train_step(self, state: np.ndarray, action: np.ndarray,
                  next_state_pos: np.ndarray, next_state_neg: np.ndarray,
                  lr: float = 0.001) -> Dict[str, float]:
        """单步训练

        Returns:
            训练指标字典
        """
        loss = self.compute_loss(state, action, next_state_pos, next_state_neg)

        energy_pos = self.energy_positive.compute_energy(state, action, next_state_pos)
        energy_neg = self.energy_negative.compute_energy(state, action, next_state_neg)

        return {
            'loss': loss,
            'energy_positive': energy_pos,
            'energy_negative': energy_neg,
            'margin_violated': 1.0 if loss > 0 else 0.0
        }

    def predict(self, state: np.ndarray, action: np.ndarray,
                return_energy: bool = True) -> np.ndarray:
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()
        best_energy = float('inf')
        best_state = state.copy()
        for _ in range(10):
            noise = np.random.randn(*state.shape) * 0.05
            candidate = state + noise
            energy = self.energy_positive.compute_energy(
                state, action, candidate)
            if energy < best_energy:
                best_energy = energy
                best_state = candidate
        if return_energy:
            return best_state, best_energy
        return best_state

    def update(self, observation) -> None:
        pass
