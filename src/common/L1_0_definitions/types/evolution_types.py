# -*- coding: utf-8 -*-
"""天道进化引擎 — 类型定义与枚举

进化资产模型 (Evolver Gene/Capsule/Event):
  - MutationCategory: 变异意图 (repair|optimize|innovate|explore)
  - StrategyMode: 进化策略 (balanced|innovate|harden|repair-only|explore)
  - EvolutionPhase: 进化阶段 (exploration|convergence|consolidation|transfer)
  - EvolutionGene: 进化基因 (可执行策略模板)
  - EvolutionCapsule: 进化胶囊 (Gene 的执行记录)
  - EvolutionEvent: 进化事件 (审计追踪)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List
from enum import Enum


class MutationCategory(str, Enum):
    """变异意图 — Evolver category: repair|optimize|innovate|explore"""
    REPAIR = "repair"
    OPTIMIZE = "optimize"
    INNOVATE = "innovate"
    EXPLORE = "explore"


class StrategyMode(str, Enum):
    """进化策略 — Evolver balanced|innovate|harden|repair-only"""
    BALANCED = "balanced"
    INNOVATE = "innovate"
    HARDEN = "harden"
    REPAIR_ONLY = "repair_only"
    EXPLORE = "explore"


from common.L1_0_definitions.types.evolution.recursive_governor_types import EvolutionPhase


# 域前缀别名 — 消除与 evolution/recursive_governor_types 的命名歧义
MetaEvolutionPhase = EvolutionPhase


@dataclass
class EvolutionGene:
    """进化基因 — Evolver Gene 资产

    存储可执行策略模板, 包含执行脚本+约束+验证
    """
    id: str
    name: str
    category: MutationCategory
    description: str = ""
    signals_match: List[str] = field(default_factory=list)
    strategy_steps: List[str] = field(default_factory=list)
    max_files: int = 20
    forbidden_paths: List[str] = field(default_factory=lambda: [".git", "__pycache__", "backup"])
    epigenetic_score: float = 0.0
    ban_count: int = 0
    success_streak: int = 0
    total_attempts: int = 0
    best_score: float = 0.0
    last_signal_key: str = ""
    learning_history: List[Dict] = field(default_factory=list)
    anti_patterns: List[str] = field(default_factory=list)
    schema_version: str = "1.6.0"
    created_at: float = field(default_factory=time.time)


@dataclass
class EvolutionCapsule:
    """进化胶囊 — Evolver Capsule 资产 (Gene 的执行记录)"""
    id: str
    gene_id: str
    trigger_signals: List[str] = field(default_factory=list)
    summary: str = ""
    confidence: float = 0.0
    outcome_score: float = 0.0
    outcome_status: str = "failed"
    blast_radius_files: int = 0
    blast_radius_lines: int = 0
    success_streak: int = 0
    execution_trace: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


@dataclass
class EvolutionEvent:
    """进化事件 — Evolver Event (审计追踪)"""
    run_id: str
    gene_id: str
    mutation_category: MutationCategory
    signals: List[str]
    outcome_score: float
    blast_radius_files: int
    summary: str = ""
    timestamp: float = field(default_factory=time.time)
