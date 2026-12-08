# -*- coding: utf-8 -*-
"""
攻击面防御 — 共享数据类型
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class InjectionVerdict(Enum):
    ACCEPT = "accept"
    ACCEPT_WITH_CAUTION = "accept_with_caution"
    NEEDS_CONSENSUS = "needs_consensus"
    NEEDS_CONFIRMATION = "needs_confirmation"
    REJECT = "reject"


@dataclass
class KGVerdictDetail:
    verdict: InjectionVerdict
    reason: str
    sources_checked: int
    confidence: float
    requires_user: bool = False
    quarantine_id: str = ""


@dataclass
class WeightHealthSnapshot:
    snapshot_id: str
    timestamp: float
    mean: float
    std: float
    kurtosis: float
    max_abs: float
    sparsity: float
    health_score: float
    is_baseline: bool = False


from common.L1_0_definitions.types.safety.guard_monitor_types import AnomalyReport
