# -*- coding: utf-8 -*-
"""反过滤泡类型定义 — L1 定义层版本

从 L4_1_models.cognitive.anti.filter.bubble 下沉的纯类型:
  ExploreMode (Enum)
  ExplorationPlan / StressTestReport (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class ExploreMode(Enum):
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    CONSERVATIVE = "conservative"
    RANDOM_WALK = "random_walk"
    ADVERSARIAL = "adversarial"


@dataclass
class ExplorationPlan:
    plan_id: str
    mode: ExploreMode = ExploreMode.BALANCED
    target_domains: List[str] = field(default_factory=list)
    suggested_queries: List[str] = field(default_factory=list)
    diversity_gain_estimated: float = 0.0
    energy_cost: float = 0.1
    created_at: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StressTestReport:
    test_id: str
    concept_challenged: str = ""
    original_belief: str = ""
    opposing_view: str = ""
    sources_for_opposing: List[Dict[str, Any]] = field(default_factory=list)
    confidence_shift: float = 0.0
    conclusion: str = ""
    action: str = "none"
    created_at: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "ExploreMode",
    "ExplorationPlan",
    "StressTestReport",
]
