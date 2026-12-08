# -*- coding: utf-8 -*-
"""自验证器类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


from common.L1_0_definitions.types.validator.runtime_validator_types import DiffSeverity


from common.L1_0_definitions.types.validator.validator_types import ModuleTrack  # noqa: E402


@dataclass
class ValidationDiff:
    module_name: str = ""
    diff_type: str = ""
    severity: str = DiffSeverity.MINOR
    details: dict = field(default_factory=dict)


from common.L4_0_engines.desktop.services._types import ValidationResult


@dataclass
class SelfValidationConfig:
    enabled: bool = True
    check_interval: float = 60.0
    strict_mode: bool = False


# 域前缀别名 — 消除与 shannon_validator_types 的命名歧义
SelfValidationResult = ValidationResult

__all__ = [
    "DiffSeverity",
    "ModuleTrack",
    "ValidationDiff",
    "ValidationResult",
    "SelfValidationConfig",
    "SelfValidationResult",
]
