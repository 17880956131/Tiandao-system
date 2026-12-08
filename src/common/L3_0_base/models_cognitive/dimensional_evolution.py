# -*- coding: utf-8 -*-
import numpy as np
from typing import Dict, Tuple, Optional, Any, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L3_0_base import BaseModule


from common.L1_0_definitions.types.evolution.recursive_governor_types import EvolutionPhase


@dataclass
class DimensionalState:
    current_dim: int = 512
    max_dim: int = 4096
    min_dim: int = 32
    phase: EvolutionPhase = EvolutionPhase.STABLE
    expansion_count: int = 0
    pruning_count: int = 0
    total_growth: int = 0
    dim_importance: np.ndarray = field(default_factory=lambda: np.zeros(1))
    dim_lifetime: np.ndarray = field(default_factory=lambda: np.zeros(1))
    dim_last_active: np.ndarray = field(default_factory=lambda: np.zeros(1))
    dim_energy: np.ndarray = field(default_factory=lambda: np.zeros(1))
    step: int = 0


class DimensionalEvolution(BaseModule):
    """
    维度演化引擎：特征维度随时间呈阶梯函数变化

    D(t)：长时间稳定 → 梯度激增 → 突然增加 → 再稳定

    负责：
    1. 阶梯式维度扩展（expanding）
    2. 低活跃维度剪枝（pruning）
    3. 余弦退火冷却期（防止频繁震荡）
    4. 维度重要性加权与寿命追踪
    5. 维度能量分配策略
    """

    def __init__(
        self,
        initial_dim: int = 512,
        max_dim: int = 4096,
        min_dim: int = 32,
        expansion_delta: int = 16,
        cool_down_steps: int = 50,
        pruning_patience: int = 200,
        min_importance_threshold: float = 0.001,
        energy_decay: float = 0.99,
    ):
        super().__init__(name='DimensionalEvolution')
        self.initial_dim = initial_dim
        self.expansion_delta = expansion_delta
        self.cool_down_steps = cool_down_steps
        self.pruning_patience = pruning_patience
        self.min_importance_threshold = min_importance_threshold
        self.energy_decay = energy_decay

        self._state = DimensionalState(
            current_dim=initial_dim,
            max_dim=max_dim,
            min_dim=min_dim,
        )
        self._state.dim_importance = np.ones(initial_dim, dtype=np.float32) * 0.5
        self._state.dim_lifetime = np.zeros(initial_dim, dtype=np.float32)
        self._state.dim_last_active = np.zeros(initial_dim, dtype=np.float32)
        self._state.dim_energy = np.ones(initial_dim, dtype=np.float32) * 0.5

        self._cool_down_counter = 0
        self._pruning_counter: Dict[int, int] = {}
        self._expansion_history: List[Tuple[int, int, str]] = []
        self._on_expand_callbacks: List[Callable] = []
        self._on_prune_callbacks: List[Callable] = []
        self._dim_to_new_dim: Dict[int, int] = {}

    def step(
        self,
        gradient_heatmap: Dict[str, Any],
        integral_state: Any,
        force_no_change: bool = False,
    ) -> DimensionalState:
        self._state.step += 1

        self._update_dim_importance(gradient_heatmap)
        self._update_dim_energy()
        self._update_dim_lifetimes()

        if force_no_change or self._cool_down_counter > 0:
            self._cool_down_counter = max(0, self._cool_down_counter - 1)
            self._state.phase = EvolutionPhase.STABLE
            return self._state

        expansion_trigger = self._should_expand(gradient_heatmap, integral_state)
        pruning_trigger = self._should_prune()

        if expansion_trigger:
            self._execute_expansion(gradient_heatmap)
        elif pruning_trigger:
            self._execute_pruning()
        else:
            self._state.phase = EvolutionPhase.STABLE

        return self._state

    def _update_dim_importance(self, gradient_heatmap: Dict[str, Any]):
        top_dims = gradient_heatmap.get("top_active_dims", [])
        if not top_dims:
            return

        self._state.dim_importance *= 0.95
        for dim_idx in top_dims:
            if 0 <= dim_idx < len(self._state.dim_importance):
                self._state.dim_importance[dim_idx] = min(
                    1.0,
                    self._state.dim_importance[dim_idx] + 0.1
                )
                self._state.dim_last_active[dim_idx] = self._state.step

    def _update_dim_energy(self):
        self._state.dim_energy *= self.energy_decay
        for i in range(len(self._state.dim_energy)):
            if self._state.dim_last_active[i] >= self._state.step - 5:
                self._state.dim_energy[i] = min(1.0, self._state.dim_energy[i] + 0.2)

    def _update_dim_lifetimes(self):
        for i in range(len(self._state.dim_lifetime)):
            if self._state.dim_importance[i] > self.min_importance_threshold:
                self._state.dim_lifetime[i] += 1

    def _should_expand(
        self,
        gradient_heatmap: Dict[str, Any],
        integral_state: Any,
    ) -> bool:
        if self._state.current_dim >= self._state.max_dim:
            return False

        gradient_norm = gradient_heatmap.get("gradient_norm", 0.0)
        explained_variance = getattr(integral_state, "explained_variance", 1.0)
        effective_dim = getattr(integral_state, "effective_dim", self._state.current_dim)

        if gradient_norm > 0.5 and explained_variance < 0.90:
            return True

        if effective_dim >= self._state.current_dim * 0.9:
            return True

        active_ratio = float(
            np.sum(self._state.dim_importance > self.min_importance_threshold)
            / max(self._state.current_dim, 1)
        )
        if active_ratio > 0.95:
            return True

        return False

    def _should_prune(self) -> bool:
        if self._state.current_dim <= self._state.min_dim:
            return False

        candidates = []
        for i in range(self._state.current_dim):
            importance = self._state.dim_importance[i]
            energy = self._state.dim_energy[i]
            steps_since_active = self._state.step - self._state.dim_last_active[i]

            if importance < self.min_importance_threshold and steps_since_active > self.pruning_patience:
                if energy < 0.01:
                    candidates.append(i)
                    self._pruning_counter[i] = self._pruning_counter.get(i, 0) + 1

        eligible = [i for i in candidates if self._pruning_counter.get(i, 0) >= 3]
        return len(eligible) > 0 and len(eligible) >= self.expansion_delta

    def _execute_expansion(self, gradient_heatmap: Dict[str, Any]):
        old_dim = self._state.current_dim
        new_dim = min(old_dim + self.expansion_delta, self._state.max_dim)

        self._state.dim_importance = np.pad(
            self._state.dim_importance,
            (0, new_dim - old_dim),
            constant_values=0.1
        )
        self._state.dim_lifetime = np.pad(
            self._state.dim_lifetime,
            (0, new_dim - old_dim),
            constant_values=0
        )
        self._state.dim_last_active = np.pad(
            self._state.dim_last_active,
            (0, new_dim - old_dim),
            constant_values=self._state.step
        )
        self._state.dim_energy = np.pad(
            self._state.dim_energy,
            (0, new_dim - old_dim),
            constant_values=0.1
        )

        self._state.current_dim = new_dim
        self._state.expansion_count += 1
        self._state.total_growth += (new_dim - old_dim)
        self._state.phase = EvolutionPhase.EXPANDING
        self._cool_down_counter = self.cool_down_steps

        self._expansion_history.append((old_dim, new_dim, "expansion"))

        for callback in self._on_expand_callbacks:
            try:
                callback(old_dim, new_dim)
            except Exception as e:
                self.logger.warning("扩展回调失败: %s", e)

        self.logger.info(
            "维度扩展: %d → %d (第%d次)", old_dim, new_dim, self._state.expansion_count
        )

    def _execute_pruning(self):
        old_dim = self._state.current_dim

        candidates = []
        for i in range(old_dim):
            if self._pruning_counter.get(i, 0) >= 3:
                candidates.append(i)

        candidates.sort(key=lambda i: self._state.dim_importance[i])

        prune_count = min(len(candidates), self.expansion_delta)
        pruned = set(candidates[:prune_count])

        keep_indices = [i for i in range(old_dim) if i not in pruned]
        new_dim = len(keep_indices)

        if new_dim < self._state.min_dim:
            return

        self._state.dim_importance = self._state.dim_importance[keep_indices]
        self._state.dim_lifetime = self._state.dim_lifetime[keep_indices]
        self._state.dim_last_active = self._state.dim_last_active[keep_indices]
        self._state.dim_energy = self._state.dim_energy[keep_indices]

        old_to_new = {}
        for new_idx, old_idx in enumerate(keep_indices):
            old_to_new[old_idx] = new_idx
        self._dim_to_new_dim = old_to_new

        self._pruning_counter = {
            old_to_new.get(old_idx, -1): count
            for old_idx, count in self._pruning_counter.items()
            if old_idx in keep_indices
        }

        self._state.current_dim = new_dim
        self._state.pruning_count += 1
        self._state.phase = EvolutionPhase.PRUNING
        self._cool_down_counter = self.cool_down_steps

        self._expansion_history.append((old_dim, new_dim, "pruning"))

        for callback in self._on_prune_callbacks:
            try:
                callback(old_dim, new_dim, pruned)
            except Exception as e:
                self.logger.warning("剪枝回调失败: %s", e)

        self.logger.info(
            "维度剪枝: %d → %d (移除%d维)", old_dim, new_dim, len(pruned)
        )

    def register_expansion_callback(self, callback: Callable):
        self._on_expand_callbacks.append(callback)

    def register_pruning_callback(self, callback: Callable):
        self._on_prune_callbacks.append(callback)

    def expand_feature_vector(
        self, features: np.ndarray, new_dim_weights: Optional[np.ndarray] = None
    ) -> np.ndarray:
        z = np.asarray(features, dtype=np.float32).flatten()
        current = z.shape[0]
        target = self._state.current_dim

        if current >= target:
            return z[:target]

        padded = np.zeros(target, dtype=np.float32)
        padded[:current] = z

        if new_dim_weights is not None:
            weights = np.asarray(new_dim_weights, dtype=np.float32).flatten()
            n = min(len(weights), target - current)
            padded[current:current + n] = weights[:n] * 0.01
        else:
            padded[current:] = np.random.randn(target - current).astype(np.float32) * 0.01

        return padded

    def contract_feature_vector(self, features: np.ndarray) -> np.ndarray:
        z = np.asarray(features, dtype=np.float32).flatten()
        if z.shape[0] <= self._state.current_dim:
            return z

        if self._dim_to_new_dim:
            result = np.zeros(self._state.current_dim, dtype=np.float32)
            for old_idx, new_idx in self._dim_to_new_dim.items():
                if old_idx < len(z):
                    result[new_idx] = z[old_idx]
            return result

        return z[:self._state.current_dim]

    def get_dimension_timeline_data(self) -> Dict[str, Any]:
        return {
            "current_dim": self._state.current_dim,
            "initial_dim": self.initial_dim,
            "max_dim": self._state.max_dim,
            "expansion_count": self._state.expansion_count,
            "pruning_count": self._state.pruning_count,
            "total_growth": self._state.total_growth,
            "phase": self._state.phase.value,
            "history": [
                {"from": old, "to": new, "type": typ}
                for old, new, typ in self._expansion_history
            ],
            "dim_importance": self._state.dim_importance.tolist(),
            "dim_energy": self._state.dim_energy.tolist(),
            "active_dim_count": int(
                np.sum(self._state.dim_importance > self.min_importance_threshold)
            ),
        }

    def reset(self):
        self._state = DimensionalState(
            current_dim=self.initial_dim,
            max_dim=self._state.max_dim,
            min_dim=self._state.min_dim,
        )
        self._state.dim_importance = np.ones(self.initial_dim, dtype=np.float32) * 0.5
        self._state.dim_lifetime = np.zeros(self.initial_dim, dtype=np.float32)
        self._state.dim_last_active = np.zeros(self.initial_dim, dtype=np.float32)
        self._state.dim_energy = np.ones(self.initial_dim, dtype=np.float32) * 0.5
        self._cool_down_counter = 0
        self._pruning_counter.clear()
        self._expansion_history.clear()
        self._dim_to_new_dim.clear()


__all__ = [
    "EvolutionPhase",
    "DimensionalState",
    "DimensionalEvolution",
]
