# -*- coding: utf-8 -*-
"""统一世界模型 — 类型定义（L1 层，纯数据）

P2-7 修复：将 WorldModelState / WorldState 下沉到 L1，
消除 L1→L3、L1→L4 金字塔违例导致的循环导入。
"""
from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional

import numpy as np


class StateType(Enum):
    """世界模型状态类型"""
    OBSERVATION = "observation"
    PREDICTION = "prediction"
    ACTION = "action"
    REWARD = "reward"


@dataclass
class WorldModelState:
    """世界模型状态（L1 定义层版本，L3 base/world/model.py 应从此导入）"""
    latent: np.ndarray
    confidence: float = 1.0
    timestamp: float = 0.0
    is_terminal: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_numpy(self) -> np.ndarray:
        return self.latent


@dataclass
class WorldState:
    """世界状态向量（L1 定义层版本，L4 transformer/cognitive/world 应从此导入）"""
    temperature: float = 0.0
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    pde_field_values: List[float] = field(default_factory=list)
    confidence: Optional[Any] = None
    data: Optional[Any] = None
    metadata: Optional[Any] = None
    state_type: Optional[Any] = None
    timestamp: Optional[Any] = None


__all__ = [
    "StateType",
    "WorldModelState",
    "WorldState",
]
