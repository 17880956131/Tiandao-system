# -*- coding: utf-8 -*-
"""认知世界 Transformer — 类型定义（L1 定义层）

从 L4_1_models.transformer.cognitive.world.transformer 下沉的纯数据类型，包含：
  - TransformerMode: Transformer 工作模式枚举
  - TransformerOutput: Transformer 输出
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional


class TransformerMode(Enum):
    LANGUAGE_ONLY = "language_only"
    COGNITIVE = "cognitive"
    WORLD = "world"
    FULL_INTEGRATION = "full_integration"


@dataclass
class TransformerOutput:
    language_tokens: Optional[Any] = None
    cognitive_prediction: Optional[Any] = None
    world_prediction: Optional[Any] = None
    attention_weights: Optional[List[Any]] = None
    confidence: float = 0.0
