# -*- coding: utf-8 -*-
"""体验学习类型定义 — L1 定义层版本

从 L4_1_models.cognitive.learner.experience 下沉的纯类型:
  ExperienceMode / CausalLinkType (str, Enum)
  CausalEdge (dataclass)

注: ExperienceTrace / HabituationCurve 因含业务方法保留原位。
"""
from __future__ import annotations
from typing import Any  # p1-cleanup auto
from dataclasses import dataclass
from enum import Enum


class ExperienceMode(str, Enum):
    BATCH_READING = "batch_reading"
    REALTIME_EXPERIENCE = "realtime_experience"
    HYBRID = "hybrid"


class CausalLinkType(str, Enum):
    TEMPORAL = "temporal"
    ACTION_RESULT = "action_result"
    SENSORY = "sensory"
    INFERRED = "inferred"


@dataclass
class CausalEdge:
    source_concept: str
    target_concept: str
    link_type: CausalLinkType
    strength: float = 0.0
    occurrences: int = 0
    first_tick: int = 0
    last_tick: int = 0
    confidence: 'Any' = None
    discovered_at: 'Any' = None
    relation_type: 'Any' = None
    source: 'Any' = None
    target: 'Any' = None
    temporal_lag: 'Any' = None


__all__ = [
    "ExperienceMode",
    "CausalLinkType",
    "CausalEdge",
]
