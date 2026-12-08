# -*- coding: utf-8 -*-
"""内源基因防火墙 — 类型与数据类

生物学映射: 系统自身DNA中积累、当前不用、被表观静默的旧能力片段。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class GeneKind(str, Enum):
    WEIGHT = "weight"
    NEURON = "neuron"
    CONCEPT = "concept"
    CAPABILITY = "capability"
    PATCH = "patch"


class GeneSource(str, Enum):
    WEIGHT_GENERATION = "weight_generation"
    NEURON_PRUNE = "neuron_prune"
    CONCEPT_DECAY = "concept_decay"
    POPULATION_FORWARD = "population_forward"
    PATCH_RESIDUE = "patch_residue"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class WakeupVerdict(str, Enum):
    APPROVE = "approve"
    APPROVE_WITH_CAUTION = "approve_with_caution"
    REJECT = "reject"
    DEFER = "defer"


class PostActivationVerdict(str, Enum):
    ABSORB = "absorb"
    ROLLBACK = "rollback"
    MONITOR = "monitor"


@dataclass
class DormantGene:
    gene_id: str
    source: GeneSource
    kind: GeneKind
    payload_ref: str
    created_at: float
    last_accessed: float
    last_activated: float
    activation_count: int = 0
    epigenetic_marker: float = 0.0
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    provenance: Dict[str, Any] = field(default_factory=dict)
    activation_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class StressReport:
    gene_id: str
    outcome: str
    behavior_score: float
    drift: Dict[str, float] = field(default_factory=dict)
    antibody_fingerprint: str = ""
    reason: str = ""


__all__ = [
    "GeneKind", "GeneSource", "RiskLevel", "WakeupVerdict",
    "PostActivationVerdict", "DormantGene", "StressReport",
]
