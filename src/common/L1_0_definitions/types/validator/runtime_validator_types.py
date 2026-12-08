# -*- coding: utf-8 -*-
"""运行时验证器类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


class DiffSeverity(Enum):
    NONE = "none"
    TOLERABLE = "tolerable"
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"
    WARNING = 'WARNING'


@dataclass
class TrackOutput:
    result: Any
    shape: str = ""
    dtype: str = ""
    elapsed_ms: float = 0.0
    error: str = ""
    success: bool = True


@dataclass
class DiffReport:
    module_name: str
    timestamp: str = ""
    passed: bool = True
    severity: DiffSeverity = DiffSeverity.NONE

    cosine_sim: float = 1.0
    l2_distance: float = 0.0
    max_abs_diff: float = 0.0
    mean_abs_diff: float = 0.0
    element_diff_pct: float = 0.0

    shape_match: bool = True
    dtype_match: bool = True
    type_match: bool = True

    prod_output: Any = None
    test_output: Any = None
    golden_output: Any = None

    details: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    message: 'Any' = None
    module: 'Any' = None


@dataclass
class ModuleTrack:
    name: str
    prod_fn: Callable
    test_fn: Optional[Callable] = None
    golden_fn: Optional[Callable] = None
    enabled: bool = True
    min_diff_severity: DiffSeverity = DiffSeverity.MINOR
    diffs: 'Any' = None
    last_checked: 'Any' = None
    module_name: 'Any' = None
    status: 'Any' = None


__all__ = [
    "DiffSeverity", "TrackOutput", "DiffReport", "ModuleTrack",
]


# 域前缀别名 — 消除与 validator/validator_types 的命名歧义
RuntimeDiffReport = DiffReport
RuntimeModuleTrack = ModuleTrack
