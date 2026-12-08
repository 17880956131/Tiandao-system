# -*- coding: utf-8 -*-
"""认知Transformer系统 — 类型定义（L1 定义层）

从 L4_1_models.transformer.cognitive.system.with.transformer 下沉的纯数据类型，包含：
  - ConsciousnessSnapshot: 意识状态快照
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConsciousnessSnapshot:
    timestamp: float = 0.0
    consciousness_energy: float = 0.5
    consciousness_entropy: float = 0.5
    world_temperature: float = 0.0
    world_position: tuple = (0.0, 0.0, 0.0)
    reasoning_confidence: float = 0.0
    reflection_count: int = 0
