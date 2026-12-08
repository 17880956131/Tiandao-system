# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import List
from enum import Enum


class GapSeverity(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    LEGACY = "legacy"


@dataclass
class GapReport:
    gap_id: str = ""
    source_module: str = ""
    missing_target: str = ""
    severity: GapSeverity = GapSeverity.MEDIUM
    referenced_by: int = 0
    resolution: str = ""
    resolved: bool = False
    stub_created: bool = False


@dataclass
class HealResult:
    total_gaps: int = 0
    resolved: int = 0
    stubs_created: int = 0
    unresolved: int = 0
    reports: List[GapReport] = field(default_factory=list)
    summary_md: str = ""

    @property
    def health_pct(self) -> float:
        if self.total_gaps == 0:
            return 100.0
        return self.resolved / self.total_gaps * 100
