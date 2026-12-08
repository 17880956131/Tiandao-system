# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class CompatibilityLevel(Enum):
    PERFECT = "perfect"
    PARTIAL = "partial"
    INCOMPATIBLE = "incompatible"
    UNKNOWN = "unknown"


from common.L5_1_system.initializer.discovery.module_discovery import ModuleInfo


@dataclass
class CheckpointInfo:
    path: str
    version: str
    module_versions: Dict[str, str] = field(default_factory=dict)
    total_params: int = 0
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadReport:
    success: bool
    compatibility: CompatibilityLevel
    matched_keys: List[str] = field(default_factory=list)
    missing_keys: List[str] = field(default_factory=list)
    unexpected_keys: List[str] = field(default_factory=list)
    shape_mismatch: List[Tuple[str, Tuple, Tuple]] = field(default_factory=list)
    migration_applied: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    active: 'Any' = None
    failed: 'Any' = None
    init_order: 'Any' = None
    load_time_ms: 'Any' = None
    loaded: 'Any' = None
    skipped: 'Any' = None
    total: 'Any' = None

    def summary(self) -> str:
        total = len(self.matched_keys) + len(self.missing_keys) + len(self.unexpected_keys)
        match_rate = len(self.matched_keys) / max(total, 1) * 100
        return (f"[{self.compatibility.value.upper()}] "
                f"匹配率={match_rate:.1f}% "
                f"({len(self.matched_keys)}/{total}) "
                f"警告={len(self.warnings)} 错误={len(self.errors)}")
