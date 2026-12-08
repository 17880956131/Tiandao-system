# -*- coding: utf-8 -*-
"""意识集成层 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.consciousness.variants.ensemble 下沉的纯数据类型，包含：
  - LayerState: 层状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class LayerState:
    name: str
    components: Dict[str, Any] = field(default_factory=dict)
    trainable_modules: List[Any] = field(default_factory=list)
    optimizers: List[Any] = field(default_factory=list)
    loss_weights: Dict[str, float] = field(default_factory=dict)
    last_loss: float = 0.0
