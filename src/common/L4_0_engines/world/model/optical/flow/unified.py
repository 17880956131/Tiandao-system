# -*- coding: utf-8 -*-
"""[DEPRECATED] 统一光流计算 — re-export 别名

迁移至 canonical: common.L4_0_engines.vision.optical_flow.unified
"""
from common.L4_0_engines.vision.optical_flow.unified import (
    UnifiedOpticalFlow,
    BaseOpticalFlowAlgorithm,
    create_optical_flow_config,
    create_unified_optical_flow,
)

__all__ = [
    "UnifiedOpticalFlow",
    "BaseOpticalFlowAlgorithm",
    "create_optical_flow_config",
    "create_unified_optical_flow",
]
