# -*- coding: utf-8 -*-
"""
ReinforcementLearner — 强化学习模块

职责:
  - 接收 reward + feedback
  - 更新 STDP 权重 (reward * lr * outer)
  - 更新认知矩阵权重 (delta_2d 调整 + norm_clip)
  - 同步 cognitive_state
  - 注册新概念到知识库

原则: 操作总线的 weights + knowledge, 不推理动作
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.context.cognitive.state.bus import CognitiveStateBus

try:
    from common.L4_0_engines.infra.component_set.component_registry import component
except ImportError:
    def component(*args, **kwargs):  # type: ignore
        """Fallback: L4 component 装饰器不可用时返回原类"""
        def _decorator(cls):
            return cls
        return _decorator


@component(provides=["reinforcement_learning"], requires=["cognitive_state_bus"], layer="core", priority=85)
class ReinforcementLearner(ToolBase):
    """奖励驱动学习 — 更新权重 + 注册概念"""

    def __init__(self, bus: "CognitiveStateBus"):
        self._bus = bus

    def learn(self, reward: float, feedback: Dict[str, Any]):
        lr = self._bus.params.get('learning_rate', 0.001)
        cm = self._bus.state.cognitive_matrix

        # 1. STDP 权重更新
        if 'stdp_weights' in self._bus.weights and cm is not None and cm.size > 0:
            flat = cm.flatten()[:self._bus.weights['stdp_weights'].shape[1]]
            update = reward * lr * np.outer(
                np.ones(self._bus.weights['stdp_weights'].shape[0]), flat)
            self._bus.weights['stdp_weights'] += update
            self._bus.save_weight('stdp_weights', self._bus.weights['stdp_weights'])

        # 2. 认知矩阵权重微调 (自适应 2D/4D)
        if 'cognitive_matrix' in self._bus.weights and cm is not None and cm.size > 0:
            delta = reward * lr * cm.astype(np.float32)
            weight = self._bus.weights['cognitive_matrix']
            if weight.ndim > 2:
                flat = weight.ravel()
                n = min(len(delta), len(flat))
                flat[:n] += delta[:n] * 0.01
                weight = flat.reshape(weight.shape)
                self._bus.weights['cognitive_matrix'] = weight
            else:
                delta_2d = np.outer(delta, delta) * 0.01
                self._bus.weights['cognitive_matrix'] += delta_2d
            norm = np.linalg.norm(self._bus.weights['cognitive_matrix'])
            if norm > 10.0:
                self._bus.weights['cognitive_matrix'] *= 10.0 / norm

            if self._bus.entity_slots:
                self._bus.entity_slots.save(
                    str(self._bus.storage_path / "weights" / "cognitive_matrix.npy"))
            else:
                self._bus.save_weight('cognitive_matrix',
                                       self._bus.weights['cognitive_matrix'])

        # 3. 同步 cognitive_state
        if 'cognitive_state' in self._bus.weights and cm is not None and cm.size > 0:
            self._bus.weights['cognitive_state'] = cm.copy()
            self._bus.save_weight('cognitive_state', self._bus.weights['cognitive_state'])

        # 4. 注册新概念
        if feedback.get('new_concept'):
            self._bus.knowledge[feedback['new_concept']] = {
                'learned_at': feedback.get('timestamp', 0),
                'confidence': reward,
                'associations': feedback.get('associations', []),
            }
            self._bus.save_knowledge()


__all__ = ["ReinforcementLearner"]
