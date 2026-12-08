# -*- coding: utf-8 -*-
import numpy as np
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
import logging

from common.L3_0_base import BaseModule


@dataclass
class IntegralState:
    z_integ: np.ndarray = field(default_factory=lambda: np.zeros(1))
    z_weighted_integ: np.ndarray = field(default_factory=lambda: np.zeros(1))
    integ_norm: float = 0.0
    effective_dim: int = 0
    explained_variance: float = 0.0
    eigenvalue_spectrum: np.ndarray = field(default_factory=lambda: np.zeros(1))
    redundancy_ratio: float = 0.0
    growth_rate: float = 0.0
    maturity_score: float = 0.0
    timestamp: int = 0


class FeatureIntegralDynamics(BaseModule):
    """
    𝐙_integ(t) = Σ 𝐳_i（特征积分）
    ||𝐙_integ(t)||：经验总量表

    负责：
    1. 滑动窗口特征积分（含衰减）
    2. 协方差特征值分布监控
    3. 维度扩展触发条件检测
    4. 概念成熟度评估
    5. 特征冗余检测与剪枝建议
    """

    def __init__(
        self,
        feature_dim: int = 512,
        window_size: int = 100,
        decay_factor: float = 0.995,
        expansion_threshold: float = 0.05,
        explained_variance_target: float = 0.95,
        maturity_convergence_threshold: float = 0.01,
    ):
        super().__init__(name='FeatureIntegralDynamics')
        self.feature_dim = feature_dim
        self.window_size = window_size
        self.decay_factor = decay_factor
        self.expansion_threshold = expansion_threshold
        self.explained_variance_target = explained_variance_target
        self.maturity_convergence_threshold = maturity_convergence_threshold

        self._state = IntegralState()
        self._state.z_integ = np.zeros(feature_dim, dtype=np.float32)
        self._state.z_weighted_integ = np.zeros(feature_dim, dtype=np.float32)
        self._state.eigenvalue_spectrum = np.zeros(feature_dim, dtype=np.float32)

        self._feature_buffer: List[np.ndarray] = []
        self._integ_history: List[float] = []
        self._growth_history: List[float] = []
        self._covariance: Optional[np.ndarray] = None
        self._eigenvalues: Optional[np.ndarray] = None
        self._step_count = 0
        self._dimensional_history: List[int] = []
        self._dimension_activation: Dict[int, int] = {}

    def accumulate(
        self,
        features: np.ndarray,
        gradient_norm: float = 0.0,
    ) -> IntegralState:
        self._step_count += 1
        z = np.asarray(features, dtype=np.float32).flatten()

        if z.shape[0] != self.feature_dim:
            padded = np.zeros(self.feature_dim, dtype=np.float32)
            n = min(z.shape[0], self.feature_dim)
            padded[:n] = z[:n]
            z = padded

        importance_weight = float(np.tanh(gradient_norm * 5.0) + 1.0) / 2.0

        self._state.z_integ = self.decay_factor * self._state.z_integ + z
        self._state.z_weighted_integ = (
            self.decay_factor * self._state.z_weighted_integ + importance_weight * z
        )

        self._state.integ_norm = float(np.linalg.norm(self._state.z_integ))
        self._state.timestamp = self._step_count

        self._feature_buffer.append(z.copy())
        if len(self._feature_buffer) > self.window_size:
            self._feature_buffer.pop(0)

        prev_integ = self._integ_history[-1] if self._integ_history else 0.0
        self._integ_history.append(self._state.integ_norm)
        if len(self._integ_history) > self.window_size:
            self._integ_history.pop(0)

        if prev_integ > 1e-8:
            growth = (self._state.integ_norm - prev_integ) / prev_integ
        else:
            growth = 0.0
        self._state.growth_rate = growth
        self._growth_history.append(growth)
        if len(self._growth_history) > self.window_size:
            self._growth_history.pop(0)

        self._update_eigen_analysis()
        self._update_maturity()

        return self._state

    def _update_eigen_analysis(self):
        if len(self._feature_buffer) < max(10, self.feature_dim // 4):
            return

        X = np.array(self._feature_buffer)
        X_centered = X - X.mean(axis=0, keepdims=True)
        self._covariance = np.cov(X_centered, rowvar=False) + np.eye(self.feature_dim) * 1e-6

        try:
            eigenvalues = np.linalg.eigvalsh(self._covariance)
            eigenvalues = np.flip(np.sort(eigenvalues))
            self._eigenvalues = eigenvalues
            self._state.eigenvalue_spectrum = eigenvalues
        except np.linalg.LinAlgError:
            return

        total_variance = float(np.sum(eigenvalues) + 1e-8)
        cumulative = np.cumsum(eigenvalues) / total_variance

        self._state.effective_dim = int(np.searchsorted(cumulative, self.explained_variance_target) + 1)
        self._state.effective_dim = min(self._state.effective_dim, self.feature_dim)
        self._state.explained_variance = float(
            cumulative[min(self._state.effective_dim - 1, len(cumulative) - 1)]
        )

        rank_estimate = int(np.sum(eigenvalues > eigenvalues[0] * 0.01))
        used = max(self._state.effective_dim, 1)
        self._state.redundancy_ratio = 1.0 - rank_estimate / max(used, 1)

    def detect_expansion_trigger(self, gradient_norm: float) -> Tuple[bool, Dict[str, Any]]:
        trigger = False
        reasons = []

        if gradient_norm > self.expansion_threshold * 10.0:
            trigger = True
            reasons.append("gradient_surge")

        if len(self._feature_buffer) >= 10:
            if self._state.explained_variance < self.explained_variance_target:
                trigger = True
                reasons.append("insufficient_explained_variance")

        if self._eigenvalues is not None and len(self._eigenvalues) > 0:
            if len(self._eigenvalues) >= 3:
                spectral_gap = self._eigenvalues[-1] / (self._eigenvalues[0] + 1e-8)
                if spectral_gap > 0.01:
                    trigger = True
                    reasons.append("spectral_gap")

        info = {
            "trigger": trigger,
            "reasons": reasons,
            "effective_dim": self._state.effective_dim,
            "explained_variance": self._state.explained_variance,
            "gradient_norm": gradient_norm,
            "expansion_threshold": self.expansion_threshold,
        }

        if self._eigenvalues is not None and len(self._eigenvalues) >= 3:
            ratios = self._eigenvalues / (self._eigenvalues[0] + 1e-8)
            info["eigenvalue_ratios"] = ratios[:10].tolist()

        return trigger, info

    def compute_pruning_suggestions(self) -> List[int]:
        if self._eigenvalues is None or len(self._eigenvalues) < self.feature_dim:
            return []

        ratios = self._eigenvalues / (self._eigenvalues[0] + 1e-8)
        pruning_candidates = []
        for i, ratio in enumerate(ratios):
            if ratio < 0.001 and i > self._state.effective_dim:
                activation_count = self._dimension_activation.get(i, 0)
                if activation_count < self._step_count * 0.01:
                    pruning_candidates.append(i)

        return pruning_candidates

    def track_dimension_activation(self, active_dims: List[int]):
        for dim in active_dims:
            self._dimension_activation[dim] = self._dimension_activation.get(dim, 0) + 1

    def _update_maturity(self):
        if len(self._growth_history) < 10:
            self._state.maturity_score = 0.0
            return

        recent_growth = np.array(self._growth_history[-10:])
        recent_mean = float(np.mean(np.abs(recent_growth)))

        if len(self._growth_history) > 20:
            earlier_growth = np.array(self._growth_history[-20:-10])
            earlier_mean = float(np.mean(np.abs(earlier_growth)))
        else:
            earlier_mean = recent_mean

        if earlier_mean > 1e-8:
            convergence = 1.0 - min(recent_mean / earlier_mean, 1.0)
        else:
            convergence = 1.0

        integ_norm_scale = float(np.tanh(self._state.integ_norm / max(self.feature_dim, 1)))
        self._state.maturity_score = convergence * integ_norm_scale

    def get_integral_curve_data(self) -> Dict[str, Any]:
        return {
            "integral_history": list(self._integ_history),
            "growth_history": list(self._growth_history),
            "current_norm": self._state.integ_norm,
            "growth_rate": self._state.growth_rate,
            "maturity_score": self._state.maturity_score,
            "effective_dim": self._state.effective_dim,
            "explained_variance": self._state.explained_variance,
            "redundancy_ratio": self._state.redundancy_ratio,
            "eigenvalue_spectrum": (
                self._state.eigenvalue_spectrum.tolist()
                if self._eigenvalues is not None
                else []
            ),
            "pruning_candidates": self.compute_pruning_suggestions(),
        }

    def should_trigger_active_learning(self) -> bool:
        if len(self._growth_history) < 20:
            return False
        recent_growth = np.mean(np.abs(self._growth_history[-10:]))
        return (
            recent_growth < self.maturity_convergence_threshold
            and self._state.maturity_score < 0.3
        )

    def reset(self):
        self._state = IntegralState()
        self._state.z_integ = np.zeros(self.feature_dim, dtype=np.float32)
        self._state.z_weighted_integ = np.zeros(self.feature_dim, dtype=np.float32)
        self._state.eigenvalue_spectrum = np.zeros(self.feature_dim, dtype=np.float32)
        self._feature_buffer.clear()
        self._integ_history.clear()
        self._growth_history.clear()
        self._covariance = None
        self._eigenvalues = None
        self._step_count = 0
        self._dimensional_history.clear()
        self._dimension_activation.clear()


__all__ = [
    "IntegralState",
    "FeatureIntegralDynamics",
]
