# -*- coding: utf-8 -*-
"""
whole_brain.state.hilbert_space — 希尔伯特意识空间状态管理

WB-CCM §7.1 明确定义：HCS 是状态载体，不是计算模块。
本模块管理 HCS 的状态生命周期：
  - 状态张量管理（态矢 |ψ⟩、密度矩阵 ρ）
  - 波传播模式存储（薛定谔方程波函数）
  - 激活模式记录（Born测量结果历史）
  - 退相干状态追踪

物理计算（演化、测量、稳定）由 whole_brain.quantum 提供，
本模块只管理计算结果的存储和检索。

内核填充记录：
  - 2026-07-15: 创建希尔伯特状态管理器（T1.2）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import logging
import numpy as np

logger = logging.getLogger("HilbertState")


@dataclass
class HilbertStateSnapshot:
    """希尔伯特意识空间状态快照"""

    dim: int = 64                                    # 空间维度
    state_vector: Optional[Any] = None               # 当前态矢 |ψ⟩
    density_matrix: Optional[Any] = None             # 密度矩阵 ρ
    wave_pattern: Optional[Dict[str, Any]] = None    # 波传播模式
    decoherence_level: float = 0.0                   # 退相干程度 [0,1]
    coherence_time: float = 0.0                      # 相干时间
    measurement_history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class HilbertStateManager:
    """希尔伯特意识空间状态管理器

    职责：
      1. 创建和初始化 HCS 状态
      2. 管理状态快照（创建、更新、检索）
      3. 追踪退相干过程
      4. 提供状态恢复接口

    注意：本管理器不执行量子计算（演化/测量/稳定），
    那些由 whole_brain.quantum 的 QuantumCognitiveSystem 等组件负责。
    本管理器只管理计算结果的存储和生命周期。
    """

    def __init__(self, dim: int = 64):
        self.dim = dim
        self._current: HilbertStateSnapshot = HilbertStateSnapshot(dim=dim)
        self._history: List[HilbertStateSnapshot] = []
        self._max_history = 100
        logger.info("希尔伯特状态管理器初始化: dim=%d", dim)

    @property
    def current(self) -> HilbertStateSnapshot:
        """获取当前状态快照"""
        return self._current

    def init_state(self, state_vector: Any = None):
        """初始化态矢

        Args:
            state_vector: 初始态矢，如为None则用零态
        """
        if state_vector is None:
            state_vector = np.zeros(self.dim, dtype=np.complex128)
            state_vector[0] = 1.0  # |0⟩ 基态

        self._current.state_vector = state_vector
        self._current.density_matrix = np.outer(state_vector, np.conj(state_vector))
        self._current.decoherence_level = 0.0
        self._current.coherence_time = 0.0
        logger.info("希尔伯特态矢初始化完成: dim=%d", self.dim)

    def update_state(
        self,
        state_vector: Any = None,
        density_matrix: Any = None,
        wave_pattern: Dict = None,
        decoherence_level: float = None,
    ):
        """更新状态（由量子计算组件调用）"""
        if state_vector is not None:
            self._current.state_vector = state_vector
        if density_matrix is not None:
            self._current.density_matrix = density_matrix
        if wave_pattern is not None:
            self._current.wave_pattern = wave_pattern
        if decoherence_level is not None:
            self._current.decoherence_level = decoherence_level

    def record_measurement(self, result: Dict[str, Any]):
        """记录一次量子测量结果"""
        self._current.measurement_history.append(result)
        if len(self._current.measurement_history) > 1000:
            self._current.measurement_history = self._current.measurement_history[-500:]

    def snapshot(self) -> HilbertStateSnapshot:
        """创建当前状态快照并存入历史"""
        import copy
        snap = copy.deepcopy(self._current)
        self._history.append(snap)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
        return snap

    def restore(self, snapshot: HilbertStateSnapshot):
        """从快照恢复状态"""
        import copy
        self._current = copy.deepcopy(snapshot)
        logger.info("希尔伯特状态恢复完成: dim=%d", self._current.dim)

    def get_coherence(self) -> float:
        """获取当前相干度（1 - 退相干程度）"""
        return 1.0 - self._current.decoherence_level

    def get_history(self, n: int = 10) -> List[HilbertStateSnapshot]:
        """获取最近n个状态快照"""
        return self._history[-n:] if self._history else []
