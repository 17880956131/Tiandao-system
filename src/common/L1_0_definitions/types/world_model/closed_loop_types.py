# -*- coding: utf-8 -*-
"""闭环世界模型类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


class WorldModelTypes:
    pass


class ClosedLoopTypes:
    pass


from common.L3_0_base.base.world.model import WorldModelConfig


from common.L3_0_base.base.world.model import WorldModelState


from common.L3_0_base.base.world.model import WorldModelPrediction


# 域前缀别名 — 消除与 lecun_types 的命名歧义
ClosedLoopWorldModelConfig = WorldModelConfig
ClosedLoopWorldState = WorldModelState
ClosedLoopWorldPrediction = WorldModelPrediction


__all__ = [
    "WorldModelTypes",
    "ClosedLoopTypes",
    "WorldModelConfig",
    "WorldModelState",
    "WorldModelPrediction",
    "ClosedLoopWorldModelConfig",
    "ClosedLoopWorldState",
    "ClosedLoopWorldPrediction",
]
