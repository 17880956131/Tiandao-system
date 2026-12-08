# -*- coding: utf-8 -*-
"""液态认知桥接 — 类型定义（L1 定义层）

从 L4_1_models.liquid.variants.cognitive_bridge 下沉的纯数据类型，包含：
  - SpikeEvent: 脉冲事件
  - EntityState: 实体状态
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SpikeEvent:
    entity_idx: int
    timestamp: float = field(default_factory=time.time)
    strength: float = 1.0


@dataclass
class EntityState:
    membrane_potential: Any
    refractory_counter: int
    last_spike_time: float
    spike_count: int
    current_input: Any
