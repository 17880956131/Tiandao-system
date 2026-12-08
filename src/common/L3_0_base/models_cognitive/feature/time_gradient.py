# -*- coding: utf-8 -*-
import numpy as np
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
import logging

from common.L3_0_base import BaseModule


@dataclass
class GradientState:
    d_z: np.ndarray = field(default_factory=lambda: np.zeros(1))
    gradient_norm: float = 0.0
    gradient_direction: np.ndarray = field(default_factory=lambda: np.zeros(1))
    curvature_estimate: float = 0.0
    phase: str = "exploration"
    adaptation_signal: float = 0.0
    timestamp: int = 0


class FeatureTimeGradient(BaseModule):
    """
    d𝐳/dt = F(𝐳(t), 𝐱(t), θ_meta(t))

    计算特征时间梯度，包含：
    1. 梯度范数追踪：反映学习速度
    2. 方向演化：检测迁移学习信号
    3. 曲率估计：二阶信息用于步长调制
    4. 学习阶段检测：探索/收敛/巩固/迁移
    """

    def __init__(self, feature_dim: int = 512, history_window: int = 50):
        super().__init__(name='FeatureTimeGradient')
        self.feature_dim = feature_dim
        self.history_window = history_window

        self._state = GradientState()
        self._state.d_z = np.zeros(feature_dim, dtype=np.float32)
        self._state.gradient_direction = np.zeros(feature_dim, dtype=np.float32)

        self._gradient_history: List[GradientState] = []
        self._direction_memory: Dict[int, np.ndarray] = {}
        self._phase_duration: Dict[str, int] = {
            "exploration": 0, "convergence": 0, "consolidation": 0, "transfer": 0
        }

        self._baseline_norm = 0.1
        self._direction_similarity_window = 10
        self._prev_gradient: Optional[np.ndarray] = None
        self._step_count = 0
        self._running_mean_norm = 0.0
        self._running_std_norm = 1.0

    def compute_gradient(
        self,
        features: np.ndarray,
        loss_gradient: Optional[np.ndarray] = None,
        meta_params: Optional[Dict[str, Any]] = None
    ) -> GradientState:
        self._step_count += 1
        if meta_params is None:
            meta_params = {}

        if loss_gradient is not None:
            d_z = np.asarray(loss_gradient, dtype=np.float32)
        else:
            d_z = self._estimate_gradient_from_features(features, meta_params)

        if d_z.shape[0] != self.feature_dim:
            if d_z.shape[0] > self.feature_dim:
                d_z = d_z[:self.feature_dim]
            else:
                padded = np.zeros(self.feature_dim, dtype=np.float32)
                padded[:d_z.shape[0]] = d_z
                d_z = padded

        self._state.d_z = d_z
        self._state.gradient_norm = float(np.linalg.norm(d_z) + 1e-8)
        self._state.gradient_direction = d_z / (self._state.gradient_norm + 1e-8)
        self._state.timestamp = self._step_count

        if self._prev_gradient is not None:
            curvature = float(
                np.linalg.norm(d_z - self._prev_gradient) / (self._state.gradient_norm + 1e-8)
            )
            self._state.curvature_estimate = 0.9 * self._state.curvature_estimate + 0.1 * curvature
        self._prev_gradient = d_z.copy()

        self._update_running_stats()
        self._state.adaptation_signal = self._compute_adaptation_signal()
        self._state.phase = self._detect_learning_phase()

        self._phase_duration[self._state.phase] += 1
        self._gradient_history.append(self._state)
        if len(self._gradient_history) > self.history_window:
            self._gradient_history.pop(0)

        return self._state

    def _estimate_gradient_from_features(
        self, features: np.ndarray, meta_params: Dict[str, Any]
    ) -> np.ndarray:
        z = np.asarray(features, dtype=np.float32).flatten()
        if z.shape[0] != self.feature_dim:
            padded = np.zeros(self.feature_dim, dtype=np.float32)
            n = min(z.shape[0], self.feature_dim)
            padded[:n] = z[:n]
            z = padded

        momentum = meta_params.get("momentum", 0.9)
        learning_rate = meta_params.get("learning_rate", 0.01)

        if hasattr(self, '_prev_features') and self._prev_features is not None:
            delta = z - self._prev_features
            if hasattr(self, '_feature_momentum') and self._feature_momentum is not None:
                delta = momentum * self._feature_momentum + (1.0 - momentum) * delta
            self._feature_momentum = delta.copy()
            d_z = delta / (np.linalg.norm(delta) + 1e-8) * learning_rate
        else:
            d_z = np.zeros(self.feature_dim, dtype=np.float32)

        self._prev_features = z.copy()
        return d_z

    def _update_running_stats(self):
        norm = self._state.gradient_norm
        decay = 0.99
        self._running_mean_norm = decay * self._running_mean_norm + (1.0 - decay) * norm
        self._running_std_norm = decay * self._running_std_norm + (1.0 - decay) * abs(
            norm - self._running_mean_norm
        )

    def _compute_adaptation_signal(self) -> float:
        norm = self._state.gradient_norm
        if self._running_std_norm > 1e-8:
            z_score = (norm - self._running_mean_norm) / self._running_std_norm
        else:
            z_score = 0.0
        curvature_weight = 1.0 / (1.0 + self._state.curvature_estimate)
        return float(np.tanh(z_score)) * curvature_weight

    def _detect_learning_phase(self) -> str:
        norm = self._state.gradient_norm
        threshold_high = max(self._baseline_norm * 3.0, self._running_mean_norm * 2.0)
        threshold_low = max(self._baseline_norm * 0.3, self._running_mean_norm * 0.1)

        if norm > threshold_high:
            similar = self._check_direction_similarity()
            if similar > 0.7 and self._prev_gradient is not None:
                return "transfer"
            return "exploration"

        if norm < threshold_low:
            return "consolidation"

        return "convergence"

    def _check_direction_similarity(self) -> float:
        if len(self._gradient_history) < 2:
            return 0.0

        recent = self._state.gradient_direction
        similarities = []
        lookback = min(self._direction_similarity_window, len(self._gradient_history) - 1)

        for i in range(1, lookback + 1):
            past_state = self._gradient_history[-(i + 1)]
            sim = float(np.dot(recent, past_state.gradient_direction))
            similarities.append(sim)

        return float(np.mean(similarities)) if similarities else 0.0

    def compute_transfer_alignment(self, concept_a_gradients: np.ndarray) -> float:
        if len(self._gradient_history) == 0:
            return 0.0
        current_dir = self._state.gradient_direction
        concept_dir = np.asarray(concept_a_gradients, dtype=np.float32)
        if concept_dir.ndim > 1:
            concept_dir = concept_dir.mean(axis=0)
        concept_dir = concept_dir / (np.linalg.norm(concept_dir) + 1e-8)
        return float(np.dot(current_dir, concept_dir))

    def get_gradient_heatmap_data(self) -> Dict[str, Any]:
        if len(self._gradient_history) == 0:
            return {"timestamps": [], "norms": [], "dimensions": []}

        timestamps = [s.timestamp for s in self._gradient_history[-self.history_window:]]
        norms = [s.gradient_norm for s in self._gradient_history[-self.history_window:]]
        phases = [s.phase for s in self._gradient_history[-self.history_window:]]

        gradient_matrix = np.array(
            [s.d_z for s in self._gradient_history[-self.history_window:]]
        )

        top_k = min(10, self.feature_dim)
        if gradient_matrix.shape[0] > 0:
            dim_variance = np.var(np.abs(gradient_matrix), axis=0)
            top_dims = np.argsort(dim_variance)[-top_k:][::-1].tolist()
        else:
            top_dims = []

        return {
            "timestamps": timestamps,
            "norms": norms,
            "phases": phases,
            "top_active_dims": top_dims,
            "phase_durations": dict(self._phase_duration),
            "current_phase": self._state.phase,
            "adaptation_signal": self._state.adaptation_signal,
            "gradient_norm": self._state.gradient_norm,
            "curvature": self._state.curvature_estimate,
        }

    def get_learning_rate_modulation(self, base_lr: float = 0.01) -> float:
        signal = self._state.adaptation_signal
        phase_mod = {
            "exploration": 1.5,
            "convergence": 1.0,
            "consolidation": 0.5,
            "transfer": 1.2,
        }
        multiplier = phase_mod.get(self._state.phase, 1.0)
        curvature_penalty = 1.0 / (1.0 + self._state.curvature_estimate)
        return base_lr * multiplier * curvature_penalty * (1.0 + 0.3 * signal)

    def reset(self):
        self._state = GradientState()
        self._state.d_z = np.zeros(self.feature_dim, dtype=np.float32)
        self._state.gradient_direction = np.zeros(self.feature_dim, dtype=np.float32)
        self._gradient_history.clear()
        self._prev_gradient = None
        self._prev_features = None
        self._feature_momentum = None
        self._step_count = 0
        self._phase_duration = {k: 0 for k in self._phase_duration}


__all__ = [
    "GradientState",
    "FeatureTimeGradient",
]
