# -*- coding: utf-8 -*-
"""
闭环世界模型 - 融合所有组件的完整实现

核心改进（根据架构分析）：
1. JEPA反馈闭环：PhysicsEngine → JEPAEncoder
2. 能量模型支持MPC规划和路径选择
3. 因果推理与预测深度集成
4. 认知矩阵与自我模型接口
5. 清晰的控制流与数据流区分
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import numpy as np
import torch
from typing import Optional, Dict, Any, Tuple, List

from common.L4_1_models.world_model.core.base_model import BaseWorldModel
from common.L4_1_models.world_model.core.types import (
    WorldModelConfig,
    WorldModelState,
    WorldModelPrediction
)
from common.L1_0_definitions.types.world_model.closed_loop_message_types import (
    MessageType,
    WorldModelMessage,
    PredictionPath,
)


class ClosedLoopWorldModel(BaseWorldModel):
    """闭环世界模型 - 完整架构实现

    核心特性：
    1. JEPA反馈闭环：物理引擎输出 → JEPA编码器更新
    2. 能量模型驱动：评估多条预测路径，选择最优
    3. 因果推理增强：因果知识影响预测
    4. 分层规划：高层意图 → 低层执行
    5. 自我感知：跟踪自身状态和能力
    """

    def __init__(self, config: Optional[WorldModelConfig] = None):
        super().__init__(config or WorldModelConfig(model_type="closed_loop"))

        self._components: Dict[str, Any] = {}
        self._message_bus: List[WorldModelMessage] = []
        self._current_step = 0

        self._init_all_components()
        self._connect_components()

    def _init_all_components(self):
        """初始化所有组件"""
        from .....component_set.perception.jepa.encoder import (
            PerceptionJEPAEncoder,
            PerceptionJEPAPredictor,
            PerceptionJEPAEncoderPredictor
        )
        from .....component_set.physics.newtonian.physics import NewtonianPhysics
        from .....component_set.physics.pde.physics import PDEPhysics
        from .....component_set.cognitive.energy.cognitive_energy_model import (
            EnergyModel,
            EnergyBasedPrediction
        )
        from .....component_set.cognitive.causal.reasoning import CausalReasoning
        from .....component_set.cognitive.hierarchical.planner import (
            HierarchicalPlanner,
            ModelPredictiveControl
        )
        from .....component_set.cognitive_recurrent import RecurrentMemory
        from .....component_set.cognitive_diffusion import DiffusionPredictor

        latent_dim = self._config.latent_dim
        action_dim = self._config.action_dim

        self._components = {
            'jepa_encoder': PerceptionJEPAEncoder(
                input_channels=3,
                output_dim=latent_dim,
                hidden_dims=[64, 128, 256]
            ),

            'jepa_predictor': PerceptionJEPAPredictor(
                state_dim=latent_dim,
                action_dim=action_dim,
                hidden_dim=512,
                num_layers=3
            ),

            'jepa_combined': PerceptionJEPAEncoderPredictor(
                input_channels=3,
                state_dim=latent_dim,
                action_dim=action_dim,
                encoder_hidden_dims=[64, 128, 256],
                predictor_hidden_dim=512
            ),

            'physics_engine': NewtonianPhysics(state_dim=latent_dim),

            'pde_engine': PDEPhysics(grid_size=16),

            'energy_model': EnergyModel(
                state_dim=latent_dim,
                action_dim=action_dim,
                hidden_dim=512,
                energy_type="mlp"
            ),

            'energy_predictor': EnergyBasedPrediction(
                state_dim=latent_dim,
                action_dim=action_dim,
                num_candidates=10
            ),

            'hierarchical_planner': HierarchicalPlanner(
                low_level_dim=latent_dim,
                high_level_dim=64,
                action_dim=action_dim,
                num_levels=3
            ),

            'mpc_planner': ModelPredictiveControl(
                state_dim=latent_dim,
                action_dim=action_dim,
                horizon=10,
                num_samples=100
            ),

            'causal_reasoning': CausalReasoning(state_dim=latent_dim),

            'memory': RecurrentMemory(state_dim=latent_dim, hidden_size=256),

            'diffusion': DiffusionPredictor(state_dim=latent_dim, steps=5)
        }

        self._current_z = None
        self._energy_history: List[float] = []
        self._prediction_errors: List[float] = []
        self._feedback_enabled = True

    def _connect_components(self):
        """建立组件连接关系"""
        self._connections = {
            'jepe_encoder': ['jepa_predictor', 'causal_reasoning'],
            'jepa_predictor': ['energy_model', 'physics_engine'],
            'physics_engine': ['energy_model', 'jepa_encoder'],
            'energy_model': ['mpc_planner'],
            'causal_reasoning': ['jepa_predictor'],
            'hierarchical_planner': ['mpc_planner'],
            'mpc_planner': ['physics_engine']
        }

    def predict(
        self,
        state: Any,
        action: Optional[Any] = None,
        horizon: int = 1,
        use_feedback: bool = True,
        use_energy_planning: bool = True,
        use_causal: bool = True
    ) -> WorldModelPrediction:
        """闭环预测 - 整合所有组件"""
        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            state_vector = np.asarray(state)

        if len(state_vector) != self._config.latent_dim:
            state_vector = self._resize_state(state_vector)

        action_dim = self._config.action_dim
        if action is None:
            action = np.zeros(action_dim)
        action = np.asarray(action).flatten()
        if len(action) < action_dim:
            action = np.pad(action, (0, action_dim - len(action)))

        if horizon == 1:
            next_state, metadata = self._closed_loop_step(
                state_vector, action, use_feedback, use_energy_planning, use_causal
            )
            trajectory = None
            uncertainty = metadata.get('energy', 0.2)
        else:
            trajectory = []
            states_history = [state_vector.copy()]

            for step in range(horizon):
                next_state, metadata = self._closed_loop_step(
                    state_vector, action, use_feedback, use_energy_planning, use_causal
                )

                uncertainty = metadata.get('energy', 0.2)

                trajectory.append(WorldModelState(
                    latent=next_state,
                    timestamp=self._current_step + step + 1,
                    confidence=max(0, 1.0 - uncertainty)
                ))

                state_vector = next_state
                states_history.append(next_state)

            next_state = trajectory[-1].latent

        self._current_step += 1

        return WorldModelPrediction(
            next_state=next_state,
            uncertainty=min(1.0, uncertainty),
            trajectory=trajectory
        )

    def _closed_loop_step(
        self,
        state: np.ndarray,
        action: np.ndarray,
        use_feedback: bool,
        use_energy_planning: bool,
        use_causal: bool
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """单步闭环预测

        流程：
        1. JEPA编码当前状态
        2. 分层规划器生成候选动作
        3. 能量模型评估多条路径
        4. 物理引擎执行预测
        5. 因果推理增强
        6. 反馈更新JEPA编码器
        """
        metadata = {}

        if self._current_z is None:
            self._current_z = state.copy()

        if use_causal:
            causal_pred, causal_explanation = self._components['causal_reasoning'].predict_with_causal_knowledge(
                state, action
            )
            metadata['causal'] = causal_explanation
        else:
            causal_pred = state

        # [P0-4 统一收口 2026-08-27] 主预测走可微 predict_dynamics 主干（与训练共享权重），
        # 使梯度回流直接改善推理输出；numpy jepa/physics/diffusion 仅作辅助校正。
        latent_z = torch.from_numpy(np.asarray(self._current_z, dtype=np.float32)).float().to(self.device)
        if latent_z.dim() == 1:
            latent_z = latent_z.unsqueeze(0)
        with torch.no_grad():
            z_pred = self.predict_dynamics(latent_z).squeeze(0).cpu().numpy()

        physics_pred = self._components['physics_engine'].step(state, action)

        diff_pred = self._components['diffusion'].predict(state)

        fused_pred = (
            z_pred * 0.35 +
            self._resize_to_latent(physics_pred) * 0.30 +
            self._resize_to_latent(diff_pred) * 0.20 +
            self._resize_to_latent(causal_pred) * 0.15
        )

        if use_energy_planning:
            physics_next, energy = self._components['energy_predictor'].predict(
                state, action, return_energy=True
            )

            energy = self._components['energy_model'].compute_energy(
                state, action, fused_pred
            )
            metadata['energy'] = energy
            metadata['energy_stats'] = self._components['energy_model'].score(
                state, action, fused_pred
            )
        else:
            energy = 0.0

        if use_feedback and self._feedback_enabled:
            self._update_jepa_from_physics(physics_pred)

        self._current_z = fused_pred
        self._components['memory'].update(fused_pred)

        if use_feedback:
            self._components['hierarchical_planner'].set_high_level_goal(fused_pred)

        self._energy_history.append(energy)
        if len(self._energy_history) > 100:
            self._energy_history.pop(0)

        prediction_error = np.mean((fused_pred - physics_pred) ** 2)
        self._prediction_errors.append(prediction_error)

        return fused_pred, metadata

    def _update_jepa_from_physics(self, physics_state: np.ndarray) -> None:
        """反馈闭环：物理引擎输出更新JEPA编码器

        这是关键的反馈路径：
        PhysicsEngine → JEPAEncoder

        使JEPA能够：
        1. 学习物理引擎的动态
        2. 纠正预测误差
        3. 自监督学习
        """
        if not self._feedback_enabled:
            return

        if self._current_z is not None:
            adaptation_rate = 0.01

            correction = (physics_state - self._current_z) * adaptation_rate

            if len(correction) == len(self._current_z):
                self._current_z = self._current_z + correction

            self._send_message(
                MessageType.FEEDBACK,
                'physics_engine',
                'jepa_encoder',
                {'correction': correction, 'source_state': physics_state}
            )

    def _send_message(self, msg_type: MessageType, source: str,
                     target: str, data: Any) -> None:
        """发送组件间消息"""
        msg = WorldModelMessage(
            msg_type=msg_type,
            source=source,
            target=target,
            data=data,
            timestamp=self._current_step
        )
        self._message_bus.append(msg)

        if len(self._message_bus) > 1000:
            self._message_bus.pop(0)

    def plan_with_energy(
        self,
        initial_state: np.ndarray,
        goal: Optional[np.ndarray] = None,
        horizon: int = 10,
        num_paths: int = 5
    ) -> Tuple[List[PredictionPath], PredictionPath]:
        """能量驱动的多路径规划

        核心改进：能量模型评估多条预测路径，选择最优
        """
        paths: List[PredictionPath] = []

        for _ in range(num_paths):
            actions = []
            states = [initial_state.copy()]
            energies = []

            current_state = initial_state.copy()

            for step in range(horizon):
                action = np.random.randn(self._config.action_dim) * 0.5

                next_state, metadata = self._closed_loop_step(
                    current_state, action,
                    use_feedback=False,
                    use_energy_planning=True,
                    use_causal=True
                )

                actions.append(action)
                states.append(next_state)
                energies.append(metadata.get('energy', 0.0))

                current_state = next_state

            total_cost = sum(energies) + 0.01 * sum(np.sum(a ** 2) for a in actions)

            if goal is not None:
                goal_distance = np.sum((current_state - goal) ** 2)
                total_cost += goal_distance

            path = PredictionPath(
                states=states,
                actions=actions,
                energies=energies,
                total_cost=total_cost
            )
            paths.append(path)

        best_path = min(paths, key=lambda p: p.total_cost)

        return paths, best_path

    def counterfactual_predict(self, state: np.ndarray,
                             intervention: Dict[str, float]) -> Dict[str, Any]:
        """反事实推理预测"""
        return self._components['causal_reasoning'].counterfactual_predict(
            state, intervention, "var_0"
        )

    def get_causal_explanation(self, variable: str = "var_0") -> str:
        """获取因果解释"""
        return self._components['causal_reasoning'].get_causal_explanation(variable)

    def update_from_experience(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        reward: Optional[float] = None
    ) -> Dict[str, float]:
        """从经验更新模型"""
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()
        next_state = np.asarray(next_state).flatten()

        self._components['causal_reasoning'].update_from_observation({
            **{f"var_{i}": float(s) for i, s in enumerate(state)},
            **{f"act_{i}": float(a) for i, a in enumerate(action)},
            **{f"next_{i}": float(s) for i, s in enumerate(next_state)}
        })

        prediction_error = np.mean((self._current_z - next_state) ** 2) if self._current_z is not None else 0.0

        self._update_jepa_from_physics(next_state)

        return {
            'prediction_error': float(prediction_error),
            'state_norm': float(np.linalg.norm(state)),
            'next_state_norm': float(np.linalg.norm(next_state))
        }

    def set_intention(self, high_level_goal: np.ndarray) -> None:
        """设置高层意图 - 影响分层规划器"""
        self._components['hierarchical_planner'].set_high_level_goal(high_level_goal)

    def get_self_state(self) -> Dict[str, Any]:
        """获取自我状态"""
        return {
            'current_z_norm': float(np.linalg.norm(self._current_z)) if self._current_z is not None else 0.0,
            'energy_mean': float(np.mean(self._energy_history)) if self._energy_history else 0.0,
            'energy_std': float(np.std(self._energy_history)) if self._energy_history else 0.0,
            'prediction_error_mean': float(np.mean(self._prediction_errors)) if self._prediction_errors else 0.0,
            'steps': self._current_step,
            'feedback_enabled': self._feedback_enabled
        }

    def _resize_to_latent(self, state: np.ndarray) -> np.ndarray:
        """调整到潜在维度"""
        if len(state) < self._config.latent_dim:
            return np.pad(state, (0, self._config.latent_dim - len(state)))
        return state[:self._config.latent_dim]

    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        return self._resize_to_latent(state)

    def reset(self) -> None:
        """重置模型状态"""
        super().reset()
        self._current_z = None
        self._energy_history = []
        self._prediction_errors = []
        self._current_step = 0
        self._message_bus = []

        if self._components.get('hierarchical_planner'):
            self._components['hierarchical_planner'].reset()

    def get_status(self) -> Dict[str, Any]:
        """获取完整状态"""
        base_status = super().get_status()
        return {
            **base_status,
            **self.get_self_state(),
            'num_messages': len(self._message_bus),
            'components': list(self._components.keys()),
            'feedback_enabled': self._feedback_enabled
        }


class CognitiveCoreAdapter(BaseModule):
    """认知核心适配器 - 与现有认知意识矩阵集成

    解决：自我模型与认知矩阵的关系问题
    """

    def __init__(self, closed_loop_model: ClosedLoopWorldModel):
        self._model = closed_loop_model
        self._cognitive_matrix_interface = None

    def connect_to_cognitive_matrix(self, matrix):
        """连接到认知意识矩阵"""
        self._cognitive_matrix_interface = matrix

    def sync_with_cognitive_matrix(self) -> None:
        """同步认知矩阵状态

        [P444] 原 update_from_world_model 空转调用已移除，由 CognitiveWorldFeedbackBridge 替代。
        历史：下方 hasattr 分支全库无 def update_from_world_model 的认知矩阵实现，恒空转；
        P443 已新建可微双向反馈桥（unified_training.yaml:1978 注册、quick_reference.yaml:548，
        引擎级验证 PASS）承担"世界模型→认知矩阵"的可微回传。
        反向通道 update_world_model_from_cognitive 保留不动。
        """
        if self._cognitive_matrix_interface is None:
            return

    def get_intention_for_cognitive_matrix(self) -> np.ndarray:
        """从世界模型获取意图供认知矩阵使用"""
        return self._model._components['hierarchical_planner'].get_high_level_goal()

    def update_world_model_from_cognitive(self, cognitive_state: Dict) -> None:
        """从认知矩阵更新世界模型"""
        if 'high_level_goal' in cognitive_state:
            goal = np.asarray(cognitive_state['high_level_goal'])
            self._model.set_intention(goal)
