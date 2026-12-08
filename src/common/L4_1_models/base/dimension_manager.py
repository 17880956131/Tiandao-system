"""维度管理器 — 已降解为薄壳（兼容占位）

正本已下沉到 common.L3_0_base.models_base.dimension_manager。
本文件保留兼容入口。

整改记录：
  - 2026-07-XX: 标记为薄壳兼容层
"""
from dataclasses import dataclass

from common.L1_0_definitions.types.modeling.dimension_types import (
    DimensionConfig,
    HardwareProfile,
)
from common.L3_0_base.models_base._types import DimensionTaskType
from common.L3_0_base.models_base.dimension_manager import DimensionManager

def get_dimension_manager(): return DimensionManager()
