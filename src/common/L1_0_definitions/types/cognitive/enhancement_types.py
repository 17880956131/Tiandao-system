# -*- coding: utf-8 -*-
"""认知增强 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.enhancements.cognitive_enhancements 下沉的纯数据类型，包含：
  - MemorySlot: 记忆槽
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemorySlot:
    concept: str
    strength: float = 0.0
    importance: float = 0.5
    timestamp: int = 0
