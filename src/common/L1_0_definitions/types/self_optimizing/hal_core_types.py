# -*- coding: utf-8 -*-
"""HAL 核心共享数据类型 — 从 L5_2_services/self_optimizing/hal_core.py 下沉"""

from __future__ import annotations

from enum import Enum


from common.L1_0_definitions.types.physics.inference_types import ParamType


__all__ = ["ParamType"]


# 域前缀别名 — 消除与 physics/inference_types 的命名歧义
HalParamType = ParamType
