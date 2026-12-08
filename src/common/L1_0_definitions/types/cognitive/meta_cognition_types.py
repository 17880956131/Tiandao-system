# -*- coding: utf-8 -*-
"""元认知层 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.meta_cognition.layer 下沉的纯数据类型，包含：
  - MetaCognitionState: 元认知状态枚举
  - MetaCognitionSnapshot: 元认知状态快照
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MetaCognitionState(Enum):
    IDLE = "idle"
    REASONING = "reasoning"
    REFLECTING = "reflecting"
    LEARNING = "learning"
    OPTIMIZING = "optimizing"


@dataclass
class MetaCognitionSnapshot:
    timestamp: float
    state: MetaCognitionState
    consciousness_energy: float
    consciousness_entropy: float
    reasoning_confidence: float
    reflection_count: int
    optimization_score: float
