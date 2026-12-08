# -*- coding: utf-8 -*-
"""光流子命名空间 - 视觉运动估算 (canonical)

迁移自: common.L4_0_engines.world.model.optical.flow (+ world.model.algorithms)
旧路径 common.L4_0_engines.world.model.optical.flow / world.model.algorithms 保留下层 re-export 别名。

归属: 视觉分解渲染工具(§3.4) — 给定已有观测做光流估算，不承担"预测下一步"。
"""
from .predictor import OpticalFlowPredictor
from .unified import (
    UnifiedOpticalFlow,
    BaseOpticalFlowAlgorithm,
    create_optical_flow_config,
    create_unified_optical_flow,
)
from .algorithms.farneback import Farneback
from .algorithms.lucas.kanade import LucasKanade
from .algorithms.raft.cpu import RAFT_CPU
from .algorithms.raft.gpu import RAFT_GPU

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
