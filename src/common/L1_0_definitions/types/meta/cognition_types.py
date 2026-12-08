# -*- coding: utf-8 -*-
"""元认知类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MetaRuleType(Enum):
    REFLECTION = "reflection"
    ADAPTATION = "adaptation"
    MONITORING = "monitoring"


from common.L1_0_definitions.types.cognitive.adaptation.types import AdaptationStrategy


# 域前缀别名 — 消除与 cognitive/adaptation/types 的命名歧义
MetaAdaptationStrategy = AdaptationStrategy


@dataclass
class MetaRule:
    rule_id: str = ""
    rule_type: str = ""
    condition: str = ""
    action: str = ""
    priority: int = 0


@dataclass
class AdaptationRecord:
    timestamp: float = 0.0
    strategy: str = ""
    result: float = 0.0
    details: str = ""


@dataclass
class MetaCognitionConfig:
    reflection_interval: int = 10
    adaptation_rate: float = 0.01


@dataclass
class SelfEvaluation:
    timestamp: float = 0.0
    aspect: str = ""
    score: float = 0.0
    confidence: float = 0.0
    reasoning: str = ""


__all__ = [
    "MetaRuleType",
    "AdaptationStrategy",
    "MetaRule",
    "AdaptationRecord",
    "MetaCognitionConfig",
    "SelfEvaluation",
]