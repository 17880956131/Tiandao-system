# -*- coding: utf-8 -*-
"""运行时自验证器类型定义 — re-export 桥接
纯类型已下沉到 L1_0_definitions.types.validator.runtime_validator_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.validator.runtime_validator_types import (
    DiffSeverity, TrackOutput, DiffReport, ModuleTrack,
)

__all__ = [
    "DiffSeverity", "TrackOutput", "DiffReport", "ModuleTrack",
]
