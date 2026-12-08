# -*- coding: utf-8 -*-
"""液态神经元 — 类型定义（L1 定义层）

从 L4_0_engines.research.liquid.neuron 下沉的纯数据类型，包含：
  - NeuronState: LTC 神经元状态
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class NeuronState:
    h: Any = None
    tau: Any = None
    r: Any = None
    membrane: Any = None
    spike: Any = None
    ACTIVE: 'Any' = None
    DEAD: 'Any' = None
    DORMANT: 'Any' = None
    DYING: 'Any' = None
    GROWING: 'Any' = None
