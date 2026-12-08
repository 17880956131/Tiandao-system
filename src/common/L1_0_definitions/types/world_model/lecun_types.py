# -*- coding: utf-8 -*-
"""LeCun 世界模型类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class WorldConfig:
    dimensions: int = 0
    params: Dict = field(default_factory=dict)


from common.L3_0_base.base.world.model import WorldModelConfig


class WorldModelSimulator:
    """[占位状态: superseded 2026-08-05] 被 CognitiveLoopBackend 取代——
    原 pass 占位，认知闭环已改接 CognitiveLoopBackend
    （L4_0_engines/cognitive/cognitive_loop_backend.py，复用 WorldModelGateway
    真实预测）。仅重导出引用（lecun/core/types.py），无生产消费；
    保留兼容占位，新功能禁止依赖。"""
    pass


from common.L3_0_base.base.world.model import WorldModelState


from common.L3_0_base.base.world.model import WorldModelPrediction


# 域前缀别名 — 消除与 closed_loop_types 的命名歧义
LecunWorldModelConfig = WorldModelConfig
LecunWorldModelState = WorldModelState
LecunWorldModelPrediction = WorldModelPrediction


__all__ = [
    "WorldConfig",
    "WorldModelConfig",
    "WorldModelSimulator",
    "WorldModelState",
    "WorldModelPrediction",
    "LecunWorldModelConfig",
    "LecunWorldModelState",
    "LecunWorldModelPrediction",
]
