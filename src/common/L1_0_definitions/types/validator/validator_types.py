# -*- coding: utf-8 -*-
"""验证器类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any


from common.L1_0_definitions.types.validator.runtime_validator_types import DiffSeverity


from common.L1_0_definitions.types.validator.runtime_validator_types import DiffReport


from common.L1_0_definitions.types.validator.runtime_validator_types import ModuleTrack


@dataclass
class ValidatorConfig:
    enabled: bool = True
    check_interval: float = 60.0
    max_diffs: int = 100
    strict_mode: bool = False


__all__ = [
    "DiffSeverity",
    "DiffReport",
    "ModuleTrack",
    "ValidatorConfig",
]


# 域前缀别名 — 消除与 validator/runtime_validator_types 的命名歧义
ValidatorDiffReport = DiffReport
ValidatorModuleTrack = ModuleTrack
