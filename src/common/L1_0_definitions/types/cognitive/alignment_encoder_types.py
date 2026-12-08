# -*- coding: utf-8 -*-
"""语言意识编码器 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.language.consciousness.language.consciousness.encoder 下沉的纯数据类型，包含：
  - AlignmentSample: 对齐训练样本
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class AlignmentSample:
    consciousness_state: Dict[str, float]
    target_narrative: str
    source_concepts: List[str]
    entropy: float = 1.0
    coherence: float = 0.5
