# -*- coding: utf-8 -*-
# DEPRECATED: WorldModelVariant 空壳枚举（仅定义变体名，无行为）。
# 变体管理请使用 WorldModelFactoryWorld (L4: common.L4_0_engines.vision.factory)
# 算法类型分类请使用 AlgorithmType (L3: common.L3_0_base.base.world.model.AlgorithmType)
# 保留此文件仅为向后兼容，禁止新增使用。
"""世界模型变体枚举"""

from enum import Enum


class WorldModelVariant(Enum):
    BASE = "base"
    PE_FIELD = "pe_field"
    JEPA = "jepa"
    OSCILLATOR = "oscillator"
    DIFFUSION = "diffusion"
    SIMPLIFIED = "simplified"
    FAST = "fast"
    UNIFIED = "unified"
