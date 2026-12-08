# -*- coding: utf-8 -*-
"""
TargetAligner — 目标-执行 两末端对齐模块

职责:
  - set_target: 设置目标状态 (概念→向量)
  - update_execution: 更新执行端状态
  - compute_gap: 计算目标与执行的欧氏距离
  - adjust_target: 根据 gap 微调目标

原则: 操作总线的 target_state / execution_state, 不做推理
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.context.cognitive.state.bus import CognitiveStateBus



class TargetAligner(BaseModule):
    """两末端对齐 — 目标 ↔ 执行"""

    def __init__(self, bus: "CognitiveStateBus"):
        self._bus = bus

    def set_target(self, concept: str, sample: np.ndarray = None):
        latent_dim = self._bus.params.get('latent_dim', 256)
        if sample is not None:
            target = sample.flatten()[:latent_dim]
        else:
            hash_val = hash(concept) % 10000
            target = np.random.randn(latent_dim) * 0.1
            target[:10] = hash_val / 10000.0
        self._bus.weights['target_state'] = target
        self._bus.save_weight('target_state', target)

    def update_execution(self, canvas_state: np.ndarray):
        latent_dim = self._bus.params.get('latent_dim', 256)
        execution = (canvas_state.flatten()[:latent_dim]
                     if canvas_state.size > 0 else np.zeros(latent_dim))
        self._bus.weights['execution_state'] = execution
        self._bus.save_weight('execution_state', execution)

    def compute_gap(self) -> float:
        target = self._bus.weights.get('target_state')
        execution = self._bus.weights.get('execution_state')
        if target is None or execution is None:
            return float('inf')
        return float(np.linalg.norm(execution - target))

    def adjust_target(self, gap: np.ndarray, cognitive: np.ndarray):
        if 'target_state' not in self._bus.weights:
            return
        self._bus.weights['target_state'] += 0.05 * gap
        self._bus.save_weight('target_state', self._bus.weights['target_state'])


__all__ = ["TargetAligner"]
