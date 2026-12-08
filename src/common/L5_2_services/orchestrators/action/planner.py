# -*- coding: utf-8 -*-
"""
ActionPlanner — 从认知状态总线读取 → 推理动作

职责:
  - 从 CognitiveStateBus 读 stdp_weights + cognitive_matrix
  - STDP 分数计算 → argmax → 动作索引
  - 不修改任何状态

原则: 只读总线, 只输出 action: int
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.context.cognitive.state.bus import CognitiveStateBus



class L5OrchestratorActionPlanner(BaseModule):
    """从总线读取 → 计算 STDP 分数 → 输出动作"""

    def __init__(self, bus: "CognitiveStateBus"):
        self._bus = bus

    def plan(self) -> int:
        stdp = self._bus.weights.get('stdp_weights')
        cm = self._bus.state.cognitive_matrix
        if stdp is None or cm is None or cm.size == 0:
            return 0
        matrix_flat = cm.flatten()[:stdp.shape[1]]
        scores = stdp @ matrix_flat
        return int(np.argmax(scores))

    def plan_with_matrix(self, matrix: np.ndarray) -> int:
        stdp = self._bus.weights.get('stdp_weights')
        if stdp is None or matrix is None or matrix.size == 0:
            return 0
        flat = matrix.flatten()[:stdp.shape[1]]
        scores = stdp @ flat
        return int(np.argmax(scores))


__all__ = []
