# -*- coding: utf-8 -*-
"""
威胁类型定义子模块

包含：ThreatLevel、AttackType、ThreatInfo
从 ai_security_defense.py 拆分，行数 ≤200
"""

from typing import Dict, Any, List
from dataclasses import dataclass
from enum import Enum


class ThreatLevel(Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AttackType(Enum):
    MODEL_POISONING = "model_poisoning"
    ADVERSARIAL_EXAMPLE = "adversarial_example"
    MODEL_THEFT = "model_theft"
    MEMBERSHIP_INFERENCE = "membership_inference"
    ATTRIBUTE_INFERENCE = "attribute_inference"
    BACKDOOR_ATTACK = "backdoor_attack"
    AI_VIRUS = "ai_virus"
    ADAPTIVE_ATTACK = "adaptive_attack"
    UNKNOWN = "unknown"


@dataclass
class ThreatInfo:
    threat_id: str
    threat_level: ThreatLevel
    attack_type: AttackType
    description: str
    source: str
    timestamp: float
    confidence: float
    affected_components: List[str]
    context: Dict[str, Any]
    handled: bool = False
    mitigation_actions: List[str] = None

    def __post_init__(self):
        if self.mitigation_actions is None:
            self.mitigation_actions = []
