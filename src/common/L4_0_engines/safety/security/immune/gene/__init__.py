# -*- coding: utf-8 -*-
"""内源基因防火墙 — 治理系统自身DNA中的休眠古病毒片段"""
from ._types import (
    DormantGene, GeneKind, GeneSource, RiskLevel,
    WakeupVerdict, PostActivationVerdict, StressReport,
)
from .vault import DormantGeneVault
from .silencer import EpigeneticSilencer
from .gate import ActivationGate
from .post_immunity import PostActivationImmunity
from .stress_scheduler import StressTestScheduler
from .budget import MutationBudget

__all__ = [
    "DormantGene", "GeneKind", "GeneSource", "RiskLevel",
    "WakeupVerdict", "PostActivationVerdict", "StressReport",
    "DormantGeneVault", "EpigeneticSilencer", "ActivationGate",
    "PostActivationImmunity", "StressTestScheduler", "MutationBudget",
]
