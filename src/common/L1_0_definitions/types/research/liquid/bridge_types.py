# -*- coding: utf-8 -*-
"""液态神经桥 — 类型定义（L1 定义层）

从 L4_0_engines.research.liquid.bridge 下沉的纯数据类型，包含：
  - BridgeChannel: 桥接通道
  - BridgeTick: 桥接时钟周期
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class BridgeChannel:
    name: str
    n_neurons: int
    tau_base: float
    priority: float = 1.0
    ltc: Optional[Any] = None


@dataclass
class BridgeTick:
    tick_id: int
    channels: Dict[str, dict]
    topology: Any
    liquid_active: int
    output_vector: Any
    dominant_channel: str
    merge_quality: float
