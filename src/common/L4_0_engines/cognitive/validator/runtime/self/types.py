# -*- coding: utf-8 -*-
"""自验证器类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.validator.self_validation_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.validator.self_validation_types import (
    DiffSeverity,
    ModuleTrack,
    ValidationDiff,
    ValidationResult,
    SelfValidationConfig,
)

__all__ = [
    "DiffSeverity",
    "ModuleTrack",
    "ValidationDiff",
    "ValidationResult",
    "SelfValidationConfig",
]
