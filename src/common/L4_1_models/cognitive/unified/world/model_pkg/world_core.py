# -*- coding: utf-8 -*-
"""统一世界模型 — 核心 Mixin

[DEPRECATED 2026-08-22] 本 Mixin 仅为噪声+EMA 的伪预测（无真实动力学），
且引用已废弃的 L1_0_definitions 类型。按概念归一化原则（见
docs/design/世界模型本质化命名清单.md），"状态→下一状态"预测的唯一权威是
BaseWorldModel；本 Mixin 保留为兼容实现并标记弃用，建议新代码直接使用
BaseWorldModel / WorldModelCore。
"""
import time
import warnings
import numpy as np
from typing import Dict, Any, List
from common.L1_0_definitions.types.cognitive.unified.world.model_pkg.types import (
    WorldModelState,
    StateType,
    WorldState
)
from common.L3_0_base import BaseModule


class WorldModelMixin(BaseModule):
    """[DEPRECATED #69 2026-12-01] 遗留世界模型 Mixin（噪声+EMA 伪预测）。

    权威基类为 :class:`BaseWorldModel`
    (``common.L3_0_base.base.world.model``)。本 Mixin 仅作向后兼容保留，
    新代码不要再继承；子类化或调用 ``init_world`` 时发出
    ``DeprecationWarning``。

    已知遗留：本类引用的 ``WorldModelState.INITIALIZING/RUNNING/STOPPED``
    枚举成员在类型迁移后已不存在，活实例化路径存在 AttributeError 风险，
    待后续 legacy 类型清理任务处理（不在 #69 范围内）。
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        warnings.warn(
            "WorldModelMixin is deprecated; use the authoritative "
            "BaseWorldModel (common.L3_0_base.base.world.model) instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    def init_world(self, state_dim=256, action_dim=64, hidden_dim=512):
        warnings.warn(
            "WorldModelMixin is deprecated; use BaseWorldModel "
            "(common.L3_0_base.base.world.model) as the authoritative "
            "world-model core instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(name='WorldModelMixin')
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.world_state = WorldModelState.INITIALIZING
        self.current_state = np.zeros(state_dim)
        self.state_history: List[WorldState] = []
        self.prediction_model = None
        self._initialized = False

    def initialize(self):
        self.world_state = WorldModelState.RUNNING
        self._initialized = True
        return True

    def observe(self, observation: np.ndarray) -> WorldState:
        if not self._initialized:
            return WorldState()
        obs = observation[:self.state_dim] if len(observation) > self.state_dim else np.pad(observation, (0, max(0, self.state_dim - len(observation))))
        self.current_state = 0.9 * self.current_state + 0.1 * obs
        state = WorldState(state_type=StateType.OBSERVATION, data=self.current_state.copy(), timestamp=time.time())
        self.state_history.append(state)
        if len(self.state_history) > 1000:
            self.state_history.pop(0)
        return state

    def predict(self, steps: int = 1) -> List[WorldState]:
        if not self._initialized:
            return []
        predictions = []
        current = self.current_state.copy()
        for _ in range(steps):
            noise = np.random.randn(self.state_dim) * 0.01
            current = 0.95 * current + noise
            predictions.append(WorldState(state_type=StateType.PREDICTION, data=current.copy(), timestamp=time.time()))
        return predictions

    def act(self, action: np.ndarray) -> WorldState:
        if not self._initialized:
            return WorldState()
        act = action[:self.action_dim] if len(action) > self.action_dim else np.pad(action, (0, max(0, self.action_dim - len(action))))
        self.current_state += act * 0.05
        return WorldState(state_type=StateType.ACTION, data=self.current_state.copy(), timestamp=time.time())

    def get_status(self) -> Dict[str, Any]:
        return {"state": self.world_state.value, "initialized": self._initialized, "history_len": len(self.state_history), "state_dim": self.state_dim}

    def shutdown(self):
        self.world_state = WorldModelState.STOPPED
        self._initialized = False
        return True
