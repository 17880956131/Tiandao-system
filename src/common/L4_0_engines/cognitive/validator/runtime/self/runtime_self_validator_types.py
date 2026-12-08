# -*- coding: utf-8 -*-
"""薄壳重导出: runtime self validator 类型
- DiffReport/DiffSeverity/ModuleTrack 来自 runtime_validator_types (runtime 语义)
- ValidationDiff/ValidationResult/SelfValidationConfig 来自 self_validation_types
"""
from common.L1_0_definitions.types.validator.runtime_validator_types import (
    DiffSeverity,
    DiffReport,
    ModuleTrack,
)
from common.L1_0_definitions.types.validator.self_validation_types import (
    ValidationDiff,
    ValidationResult,
    SelfValidationConfig,
)

__all__ = [
    "DiffSeverity",
    "DiffReport",
    "ModuleTrack",
    "ValidationDiff",
    "ValidationResult",
    "SelfValidationConfig",
]
