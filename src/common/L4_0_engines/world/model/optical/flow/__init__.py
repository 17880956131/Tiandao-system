# -*- coding: utf-8 -*-
"""[DEPRECATED] 光流子命名空间 — 迁移自 common.L4_0_engines.vision.optical_flow

本包已迁移至 canonical 路径 common.L4_0_engines.vision.optical_flow。
此处保留下层 re-export 别名以兼容历史引用。新代码请直接使用 canonical 路径。
"""
from common.L4_0_engines.vision.optical_flow import (
    OpticalFlowPredictor,
    UnifiedOpticalFlow,
    BaseOpticalFlowAlgorithm,
    create_optical_flow_config,
    create_unified_optical_flow,
    Farneback,
    LucasKanade,
    RAFT_CPU,
    RAFT_GPU,
)

__all__ = [
    "OpticalFlowPredictor",
    "UnifiedOpticalFlow",
    "BaseOpticalFlowAlgorithm",
    "create_optical_flow_config",
    "create_unified_optical_flow",
    "Farneback",
    "LucasKanade",
    "RAFT_CPU",
    "RAFT_GPU",
]
