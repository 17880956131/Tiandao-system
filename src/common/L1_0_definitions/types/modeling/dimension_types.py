# -*- coding: utf-8 -*-
"""维度管理 — 类型定义（L1 定义层）

从 L4_1_models.base.dimension_manager 下沉的纯数据类型，包含：
  - DimensionConfig: 维度配置
  - HardwareProfile: 硬件配置
"""
from __future__ import annotations

from dataclasses import dataclass


from common.L3_0_base.models_base._types import DimensionConfig


from common.L1_0_definitions.types.self.evolving.types import HardwareProfile


# 域前缀别名 — 消除与 self/evolving/types 的命名歧义
DimensionHardwareProfile = HardwareProfile
