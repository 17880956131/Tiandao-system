# -*- coding: utf-8 -*-
"""
whole_brain.state — 全脑状态管理层（魂层）

定位（WB-CCM §7.1）：
  希尔伯特意识空间（HCS）是"状态载体"（场），不是计算模块。
  本模块负责全脑状态的管理、持久化、恢复——包括：
    1. 希尔伯特意识空间的状态管理（态矢、密度矩阵、波传播模式）
    2. 全脑状态统一管理（22脑区激活状态、工作记忆、反馈回路信号）

物理实现 100% 在 common/ 对应层，本目录为薄壳+状态管理编排。

内核填充记录：
  - 2026-07-15: 创建状态管理层（T1.2）
"""

from whole_brain.state.hilbert_space import HilbertStateManager
from whole_brain.state.brain_state import BrainStateManager

__all__ = [
    "HilbertStateManager",
    "BrainStateManager",
    "get_hilbert_state_manager",
    "get_brain_state_manager",
]


def get_hilbert_state_manager(dim: int = 64):
    """获取希尔伯特意识空间状态管理器"""
    return HilbertStateManager(dim=dim)


def get_brain_state_manager():
    """获取全脑状态管理器"""
    return BrainStateManager()
