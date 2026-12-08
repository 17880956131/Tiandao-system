# -*- coding: utf-8 -*-
"""意图变体 — 类型定义（L1 定义层）

从 L4_1_models.transformer.variants.intent 下沉的纯数据类型，包含：
  - IntentResult: 意图识别结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple


@dataclass
class IntentResult:
    intent_id: int
    intent_name: str
    confidence: float
    distribution: Any = None
    embedding: Any = None
    top_k: List[Tuple[str, float]] = field(default_factory=list)
