# -*- coding: utf-8 -*-
"""意图追踪 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.intent.trace 下沉的纯数据类型，包含：
  - IntentTraceSnapshot: 意图追踪快照
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class IntentTraceSnapshot:
    step: int
    timestamp: float
    active_intents: List[Tuple[str, float]]
    total_activation: float
    dominant_intent: str
    dominant_strength: float
    energy: float
