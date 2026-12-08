# -*- coding: utf-8 -*-
"""
分层规划器 - 杨立昆世界模型核心组件

在不同时间粒度上进行预测和规划：
- 高层：决定策略、长期目标
- 低层：执行细节、短期控制

支持 hierarchical planning 和 model predictive control (MPC)
"""

import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Callable

from ..base_model import BaseCognitiveComponent


class HierarchicalPlanner(BaseCognitiveComponent):
    """分层规划器 - 实现多时间尺度的预测和规划

    核心思想（来自杨立昆）：
    - 高层预测器：预测长期概念变化（秒~分钟级）
    - 低层预测器：预测短期物理演化（毫秒~秒级）
    - 高层抽象作为低层预测的条件输入
    """

    def __init__(
        self,
        low_level_dim: int = 256,
        high_level_dim: int = 64,
        action_dim: int = 10,
        num_levels: int = 3,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(low_level_dim)
        self.high_level_dim = high_level_dim
        self.action_dim = action_dim
        self.num_levels = num_levels

        self._planner_weights = None
        self._initialize_weights()

        self._high_level_state = None
        self._trajectory_cache = []

    def _initialize_weights(self):
        """初始化分层规划器权重"""
        self._planner_weights = {}

        for level in range(self.num_levels):
            level_dim = self.high_level_dim if level > 0 else self._state_dim
            next_level_dim = self.high_level_dim if level < self.num_levels - 1 else self._state_dim

            self._planner_weights[f'level{level}_fc1'] = np.random.randn(
                level_dim + self.action_dim, level_dim
            ) * 0.02
            self._planner_weights[f'level{level}_fc2'] = np.random.randn(
                level_dim, next_level_dim
            ) * 0.02

    def predict(self, low_state: np.ndarray, action: np.ndarray,
                planning_horizon: int = 10) -> Tuple[np.ndarray, List[np.ndarray]]:
        """分层预测

        Args:
            low_state: 低层状态
            action: 动作
            planning_horizon: 规划视野

        Returns:
            (最终高层状态, 各层轨迹)
        """
        if self._high_level_state is None:
            self._high_level_state = self._encode_to_high_level(low_state)

        current_low = np.asarray(low_state).flatten()
        current_high = self._high_level_state.copy()

        trajectories = []

        for t in range(planning_horizon):
            next_high = self._predict_level(current_high, action, level=0)
            next_low = self._predict_level(current_low, action, level=self.num_levels - 1)

            trajectories.append({
                'high': next_high.copy(),
                'low': next_low.copy()
            })

            current_high = next_high
            current_low = next_low

        self._high_level_state = current_high
        self._trajectory_cache = trajectories

        return current_high, trajectories

    def _encode_to_high_level(self, low_state: np.ndarray) -> np.ndarray:
        """将低层状态编码为高层状态"""
        low_state = np.asarray(low_state).flatten()
        high = low_state @ self._planner_weights['level0_fc1']
        high = np.tanh(high)
        high = high @ self._planner_weights['level0_fc2']
        return high

    def _predict_level(self, state: np.ndarray, action: np.ndarray, level: int) -> np.ndarray:
        """单层预测"""
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()

        x = np.concatenate([state, action])

        h = x @ self._planner_weights[f'level{level}_fc1']
        h = np.tanh(h)
        next_state = h @ self._planner_weights[f'level{level}_fc2']

        return next_state

    def get_high_level_goal(self) -> np.ndarray:
        """获取当前高层目标"""
        if self._high_level_state is None:
            return np.zeros(self.high_level_dim)
        return self._high_level_state.copy()

    def set_high_level_goal(self, goal: np.ndarray) -> None:
        """设置高层目标"""
        self._high_level_state = np.asarray(goal).flatten()

    def reset(self) -> None:
        """重置规划器状态"""
        self._high_level_state = None
        self._trajectory_cache = []


class ModelPredictiveControl(BaseCognitiveComponent):
    """模型预测控制（MPC）- 基于能量优化的规划

    核心思想：
    - 采样多个候选动作序列
    - 使用世界模型评估每个序列
    - 选择能量最低（最优）的序列
    - 执行第一步，然后重新规划
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        horizon: int = 10,
        num_samples: int = 100,
        temperature: float = 1.0,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.temperature = temperature

        self._mpc_weights = None
        self._initialize_weights()

        self._best_action_sequence = None

    def _initialize_weights(self):
        """初始化MPC权重"""
        self._mpc_weights = np.random.randn(
            self._state_dim + self.action_dim,
            self._state_dim
        ) * 0.02

    def plan(self, state: np.ndarray, goal: Optional[np.ndarray] = None,
            dynamics_fn: Optional[Callable] = None) -> Tuple[np.ndarray, List[np.ndarray]]:
        """MPC规划

        Args:
            state: 当前状态
            goal: 目标状态（可选）
            dynamics_fn: 动力学模型函数（可选，默认使用内置模型）

        Returns:
            (最优动作序列, 各步状态轨迹)
        """
        state = np.asarray(state).flatten()

        if dynamics_fn is None:
            dynamics_fn = self._default_dynamics

        all_costs = []

        for _ in range(self.num_samples):
            action_sequence = self._sample_action_sequence()
            states, total_cost = self._rollout(state, action_sequence, goal, dynamics_fn)
            all_costs.append((action_sequence, states, total_cost))

        best_idx = np.argmin([c[2] for c in all_costs])
        best_actions, best_states, best_cost = all_costs[best_idx]

        self._best_action_sequence = best_actions

        return best_actions, best_states

    def _sample_action_sequence(self) -> np.ndarray:
        """采样动作序列"""
        actions = np.random.randn(self.horizon, self.action_dim) * 0.5
        return actions

    def _default_dynamics(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """默认动力学模型"""
        x = np.concatenate([state, action])
        next_state = x @ self._mpc_weights
        return next_state

    def _rollout(self, initial_state: np.ndarray, actions: np.ndarray,
                goal: Optional[np.ndarray],
                dynamics_fn: Callable) -> Tuple[List[np.ndarray], float]:
        """展开动作序列评估成本"""
        current_state = initial_state.copy()
        states = [current_state]
        total_cost = 0.0

        for action in actions:
            next_state = dynamics_fn(current_state, action)

            cost = self._compute_cost(current_state, action, next_state, goal)
            total_cost += cost

            current_state = next_state
            states.append(current_state)

        return states, total_cost

    def _compute_cost(self, state: np.ndarray, action: np.ndarray,
                      next_state: np.ndarray, goal: Optional[np.ndarray]) -> float:
        """计算单步成本"""
        state_cost = np.sum((next_state - state) ** 2)
        action_cost = 0.01 * np.sum(action ** 2)

        cost = state_cost + action_cost

        if goal is not None:
            goal_cost = np.sum((next_state - goal) ** 2)
            cost += goal_cost

        return cost

    def get_first_action(self) -> np.ndarray:
        """获取规划的第一个动作"""
        if self._best_action_sequence is None:
            return np.zeros(self.action_dim)
        return self._best_action_sequence[0].copy()

    def predict(self, state: np.ndarray, horizon: int = 1) -> np.ndarray:
        """预测未来状态（实现 ICognitiveComponent 接口）"""
        actions, states = self.plan(state, horizon=horizon)
        return states[-1] if states else state

    def update(self, state: np.ndarray) -> None:
        """更新认知状态（实现 ICognitiveComponent 接口）"""
        pass


class CuriosityDrivenExploration(BaseCognitiveComponent):
    """好奇心驱动的探索 - 内在奖励机制

    核心思想：
    - 利用预测误差作为内在奖励
    - 鼓励探索不确定性高的区域
    - 结合外部奖励和内在奖励
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 10,
        intrinsic_weight: float = 0.1,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(state_dim)
        self.action_dim = action_dim
        self.intrinsic_weight = intrinsic_weight

        self._forward_weights = None
        self._initialize_weights()

        self._state_counts = {}
        self._novelty_bonus = 1.0

    def _initialize_weights(self):
        """初始化预测网络"""
        self._forward_weights = np.random.randn(
            self._state_dim + self.action_dim,
            self._state_dim
        ) * 0.02

    def compute_intrinsic_reward(self, state: np.ndarray, action: np.ndarray,
                                 next_state: np.ndarray) -> float:
        """计算内在奖励（基于预测误差）

        Args:
            state: 当前状态
            action: 执行的动作
            next_state: 实际到达的状态

        Returns:
            内在奖励值
        """
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()
        next_state = np.asarray(next_state).flatten()

        predicted_next = self._forward(state, action)

        prediction_error = np.sum((next_state - predicted_next) ** 2)

        intrinsic_reward = self.intrinsic_weight * prediction_error

        self._update_state_counts(state)

        novelty = self._compute_novelty(state)
        intrinsic_reward += self.novelty_bonus * novelty

        return float(intrinsic_reward)

    def _forward(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """前向预测"""
        x = np.concatenate([state, action])
        predicted = x @ self._forward_weights
        return predicted

    def _compute_novelty(self, state: np.ndarray) -> float:
        """计算新颖性（基于状态访问计数）"""
        state_key = tuple(np.round(state, 1).astype(int))
        count = self._state_counts.get(state_key, 0)

        if count == 0:
            return 1.0
        return 1.0 / np.sqrt(count + 1)

    def _update_state_counts(self, state: np.ndarray) -> None:
        """更新状态访问计数"""
        state_key = tuple(np.round(state, 1).astype(int))
        self._state_counts[state_key] = self._state_counts.get(state_key, 0) + 1

    def update_predictor(self, state: np.ndarray, action: np.ndarray,
                        next_state: np.ndarray, lr: float = 0.001) -> float:
        """更新预测器（减少预测误差）"""
        state = np.asarray(state).flatten()
        action = np.asarray(action).flatten()
        next_state = np.asarray(next_state).flatten()

        predicted = self._forward(state, action)
        error = next_state - predicted

        grad = np.outer(np.concatenate([state, action]), error)
        self._forward_weights += lr * grad

        mse = np.mean(error ** 2)
        return float(mse)

    def get_status(self) -> Dict[str, Any]:
        """获取状态统计"""
        return {
            'num_visited_states': len(self._state_counts),
            'novelty_bonus': self.novelty_bonus,
            'intrinsic_weight': self.intrinsic_weight
        }
