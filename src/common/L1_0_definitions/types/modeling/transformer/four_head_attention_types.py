# -*- coding: utf-8 -*-
"""四头注意力 — 类型定义（L1 定义层）

从 L4_1_models.transformer.archive.four.head.attention 下沉的纯数据类型，包含：
  - AttentionOutput: 注意力输出
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class AttentionOutput:
    output: Any = None
    attention_weights: Any = None
    intent_scores: Optional[Any] = None
