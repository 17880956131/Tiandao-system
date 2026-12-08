# -*- coding: utf-8 -*-
"""闭环世界模型消息类型定义 — L1 定义层版本

从 L4_1_models.world_model.models.closed.loop.world.model 下沉的纯类型:
  MessageType (Enum)
  WorldModelMessage / PredictionPath (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


from common.L1_0_definitions.types.system.communication_types import MessageType


@dataclass
class WorldModelMessage:
    """标准化消息结构"""
    msg_type: MessageType
    source: str
    target: str
    data: Any
    timestamp: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictionPath:
    """预测路径"""
    states: List[Any]
    actions: List[Any]
    energies: List[float]
    total_cost: float


__all__ = [
    "MessageType",
    "WorldModelMessage",
    "PredictionPath",
]


# 域前缀别名 — 消除与 system/communication_types 的命名歧义
ClosedLoopMessageType = MessageType
