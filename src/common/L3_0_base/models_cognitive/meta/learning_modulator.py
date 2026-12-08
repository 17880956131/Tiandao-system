# -*- coding: utf-8 -*-
import numpy as np
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
import logging

from ..feature.time_gradient import FeatureTimeGradient, GradientState
from ..feature.integral_dynamics import FeatureIntegralDynamics, IntegralState
from ..dimensional_evolution import DimensionalEvolution, DimensionalState

from common.L3_0_base import BaseModule


@dataclass
class MetaLearningState:
    gradient_state: Optional[GradientState] = None
    integral_state: Optional[IntegralState] = None
    dimensional_state: Optional[DimensionalState] = None
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0001
    overlay_alpha: float = 0.3
    active_learning_triggered: bool = False
    concept_maturity_score: float = 0.0
    transfer_alignment: float = 0.0
    step: int = 0


class MetaLearningModulator(BaseModule):
    """
    元学习调制器：学习如何学习

    整合特征时间梯度、特征积分动力学、维度演化三大子系统，
    为天道系统提供统一的元学习控制接口。

    功能：
    1. 动态学习率调制（根据梯度相位）
    2. 权重叠加系数 α_t 自适应
    3. 特征维度阶梯式演化
    4. 概念成熟度→知识图谱固化触发
    5. 主动学习触发（积分增长率过低时）
    6. 遗传算法超参数动态调优
    7. 可视化数据导出（轨迹投影/热力图/积分曲线/维度-时间图）
    """

    def __init__(
        self,
        feature_dim: int = 512,
        max_dim: int = 4096,
        min_dim: int = 32,
        history_window: int = 100,
        base_learning_rate: float = 0.01,
        base_momentum: float = 0.9,
        base_weight_decay: float = 1e-4,
        base_overlay_alpha: float = 0.3,
    ):
        super().__init__(name='MetaLearningModulator')
        self.feature_dim = feature_dim

        self.gradient_tracker = FeatureTimeGradient(
            feature_dim=feature_dim, history_window=history_window
        )
        self.integral_dynamics = FeatureIntegralDynamics(
            feature_dim=feature_dim, window_size=history_window
        )
        self.dimensional_evolution = DimensionalEvolution(
            initial_dim=feature_dim,
            max_dim=max_dim,
            min_dim=min_dim,
        )

        self._state = MetaLearningState(
            learning_rate=base_learning_rate,
            momentum=base_momentum,
            weight_decay=base_weight_decay,
            overlay_alpha=base_overlay_alpha,
        )

        self._base_lr = base_learning_rate
        self._base_momentum = base_momentum
        self._base_weight_decay = base_weight_decay
        self._base_alpha = base_overlay_alpha

        self._concept_gradients: Dict[str, np.ndarray] = {}
        self._maturity_history: List[float] = []

    def tick(
        self,
        features: np.ndarray,
        loss_gradient: Optional[np.ndarray] = None,
        concept_name: Optional[str] = None,
    ) -> MetaLearningState:
        self._state.step += 1

        gradient_state = self.gradient_tracker.compute_gradient(
            features=features,
            loss_gradient=loss_gradient,
            meta_params={
                "momentum": self._state.momentum,
                "learning_rate": self._state.learning_rate,
            },
        )
        self._state.gradient_state = gradient_state

        self._update_modulated_hyperparams()

        integral_state = self.integral_dynamics.accumulate(
            features=features,
            gradient_norm=gradient_state.gradient_norm,
        )
        self._state.integral_state = integral_state

        grad_heatmap = self.gradient_tracker.get_gradient_heatmap_data()
        self.integral_dynamics.track_dimension_activation(grad_heatmap.get("top_active_dims", []))

        dimensional_state = self.dimensional_evolution.step(
            gradient_heatmap=grad_heatmap,
            integral_state=integral_state,
        )
        self._state.dimensional_state = dimensional_state

        if concept_name is not None:
            self._register_concept(concept_name, features)

        self._state.concept_maturity_score = integral_state.maturity_score
        self._state.active_learning_triggered = self.integral_dynamics.should_trigger_active_learning()

        self._maturity_history.append(self._state.concept_maturity_score)

        return self._state

    def _update_modulated_hyperparams(self):
        gs = self._state.gradient_state
        if gs is None:
            return

        self._state.learning_rate = self.gradient_tracker.get_learning_rate_modulation(
            self._base_lr
        )

        phase_mod = {"exploration": 1.1, "convergence": 1.0, "consolidation": 1.05, "transfer": 0.95}
        self._state.momentum = self._base_momentum * phase_mod.get(gs.phase, 1.0)

        adapt = gs.adaptation_signal
        self._state.weight_decay = self._base_weight_decay * (1.0 - 0.5 * abs(adapt))

        if gs.gradient_norm > 0.5:
            self._state.overlay_alpha = max(0.1, self._base_alpha - 0.2)
        elif gs.gradient_norm < 0.01:
            self._state.overlay_alpha = min(0.9, self._base_alpha + 0.1)
        else:
            self._state.overlay_alpha = self._base_alpha

    def _register_concept(self, name: str, features: np.ndarray):
        z = np.asarray(features, dtype=np.float32).flatten()
        if name not in self._concept_gradients:
            self._concept_gradients[name] = z.copy()
        else:
            stored = self._concept_gradients[name]
            if stored.shape[0] < z.shape[0]:
                padded = np.zeros(z.shape[0], dtype=np.float32)
                padded[:stored.shape[0]] = stored
                stored = padded
            elif stored.shape[0] > z.shape[0]:
                z_padded = np.zeros(stored.shape[0], dtype=np.float32)
                z_padded[:z.shape[0]] = z
                z = z_padded
            self._concept_gradients[name] = 0.9 * stored + 0.1 * z

    def compute_transfer_to(self, concept_name: str) -> float:
        if concept_name not in self._concept_gradients:
            return 0.0
        return self.gradient_tracker.compute_transfer_alignment(
            self._concept_gradients[concept_name]
        )

    def get_overlay_coefficients(self) -> Dict[str, float]:
        alpha = self._state.overlay_alpha
        maturity = self._state.concept_maturity_score
        transfer = self._state.transfer_alignment

        return {
            "new_weight": alpha,
            "existing_weight": 1.0 - alpha,
            "knowledge_ratio": min(1.0, maturity),
            "transfer_gate": float(np.tanh(transfer * 3.0)),
        }

    def should_solidify_to_knowledge_graph(self, threshold: float = 0.7) -> bool:
        return self._state.concept_maturity_score >= threshold

    def get_genetic_hyperparams(self) -> Dict[str, float]:
        gs = self._state.gradient_state
        if gs is None:
            return {"mutation_rate": 0.1, "crossover_rate": 0.7, "elite_ratio": 0.1}

        norm = gs.gradient_norm
        phase = gs.phase

        phase_mutation = {"exploration": 0.2, "convergence": 0.1, "consolidation": 0.05, "transfer": 0.12}
        mutation_rate = float(np.clip(phase_mutation.get(phase, 0.1) * (1.0 + norm), 0.01, 0.5))

        crossover_rate = float(np.clip(0.7 + 0.2 * (1.0 - norm), 0.3, 0.95))

        elite_ratio = float(np.clip(0.05 + 0.1 * norm, 0.02, 0.3))

        return {
            "mutation_rate": mutation_rate,
            "crossover_rate": crossover_rate,
            "elite_ratio": elite_ratio,
            "population_size_boost": 1.0 + int(norm * 2),
        }

    def get_visualization_data(self) -> Dict[str, Any]:
        grad_data = self.gradient_tracker.get_gradient_heatmap_data()
        integ_data = self.integral_dynamics.get_integral_curve_data()
        dim_data = self.dimensional_evolution.get_dimension_timeline_data()

        return {
            "gradient": grad_data,
            "integral": integ_data,
            "dimensional": dim_data,
            "meta_state": {
                "learning_rate": self._state.learning_rate,
                "momentum": self._state.momentum,
                "weight_decay": self._state.weight_decay,
                "overlay_alpha": self._state.overlay_alpha,
                "concept_maturity": self._state.concept_maturity_score,
                "active_learning": self._state.active_learning_triggered,
                "step": self._state.step,
            },
        }

    def get_flat_features(self) -> np.ndarray:
        grad = self._state.gradient_state
        integ = self._state.integral_state

        components = []

        if grad is not None:
            components.append(grad.d_z.astype(np.float32))
        else:
            components.append(np.zeros(self.feature_dim, dtype=np.float32))

        if integ is not None:
            components.append(
                integ.z_weighted_integ[:self.feature_dim].astype(np.float32)
                / (integ.integ_norm + 1e-8)
            )
        else:
            components.append(np.zeros(self.feature_dim, dtype=np.float32))

        concat = np.concatenate(components)
        norm = np.linalg.norm(concat) + 1e-8
        return (concat / norm).astype(np.float32)

    def reset(self):
        self.gradient_tracker.reset()
        self.integral_dynamics.reset()
        self.dimensional_evolution.reset()
        self._state = MetaLearningState(
            learning_rate=self._base_lr,
            momentum=self._base_momentum,
            weight_decay=self._base_weight_decay,
            overlay_alpha=self._base_alpha,
        )
        self._concept_gradients.clear()
        self._maturity_history.clear()


__all__ = [
    "MetaLearningState",
    "MetaLearningModulator",
]
