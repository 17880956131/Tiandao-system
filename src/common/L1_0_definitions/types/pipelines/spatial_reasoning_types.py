# -*- coding: utf-8 -*-
"""空间推理 — 类型定义（L1 定义层）

从 L4_0_engines.pipelines.spatial.reasoning 下沉的纯数据类型，包含：
  - ReasoningResult: 推理结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time


@dataclass
class ReasoningResult:
    query: str = ""
    embedding_result: Optional[Any] = None
    prompt_text: str = ""
    api_state: Dict[str, Any] = field(default_factory=dict)
    causal_relations: List[Dict[str, Any]] = field(default_factory=list)
    predicted_next: Optional[Any] = None
    spatial_consistency: float = 0.5
    phi_value: float = 0.0
    timestamp: float = field(default_factory=time.time)
    confidence: 'Any' = None
    is_reasonable: 'Any' = None
    reasoning: 'Any' = None
    suggestions: 'Any' = None


# 域前缀别名 — 消除与 cognitive/vla_types 的命名歧义
SpatialReasoningResult = ReasoningResult
