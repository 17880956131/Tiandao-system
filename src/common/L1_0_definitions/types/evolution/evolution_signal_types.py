# -*- coding: utf-8 -*-
"""演化信号 — 类型定义（L1 定义层）

从 L4_0_engines.evolution.variants.signals 下沉的纯数据类型，包含：
  - EvolutionSignal: 进化信号
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class EvolutionSignal:
    key: str
    category: str
    strength: float
    source: str = ""
    metadata: Dict[Any, Any] = field(default_factory=dict)
