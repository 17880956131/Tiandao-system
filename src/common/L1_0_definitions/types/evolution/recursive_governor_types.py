# -*- coding: utf-8 -*-
"""递归演化治理器 — 类型定义（L1 定义层）

从 L4_0_engines.evolution.recursive.evolution.governor 下沉的纯数据类型，包含：
  - EvolutionPhase: 演化阶段枚举
"""
from __future__ import annotations

from enum import Enum


class EvolutionPhase(Enum):
    IDLE = "idle"
    DESIRE_DETECTED = "desire_detected"
    SANDBOX_GENERATION = "sandbox_generation"
    TRIPLE_VERIFICATION = "triple_verification"
    DEPTH_VALIDATION = "depth_validation"
    AWAITING_USER = "awaiting_user"
    ATOMIC_SWITCH = "atomic_switch"
    STATE_MIGRATION = "state_migration"
    KNOWLEDGE_WRITEBACK = "knowledge_writeback"
    COMPLETED = "completed"
    REJECTED = "rejected"
    DISCARDED = "discarded"
    CONSOLIDATION = 'CONSOLIDATION'
    CONVERGENCE = 'CONVERGENCE'
    EXPLORATION = 'EXPLORATION'
    TRANSFER = 'TRANSFER'
    EXPANDING = 'EXPANDING'
    PRUNING = 'PRUNING'
    REORGANIZING = 'REORGANIZING'
    STABLE = 'STABLE'


# 域前缀别名 — 消除与 evolution_types 的命名歧义
GovernorEvolutionPhase = EvolutionPhase
