# -*- coding: utf-8 -*-
"""语言生成器 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.language.generator 下沉的纯数据类型，包含：
  - GenerationContext: 生成上下文
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenerationContext:
    user_query: str = ""
    query_embedding: Optional[Any] = None
    intent: str = "fact_lookup"
    entities: List[str] = field(default_factory=list)
    energy: float = 0.7
    attention_concepts: List[str] = field(default_factory=list)
    gradient_phase: str = "unknown"
    maturity_score: float = 0.0
    kg_facts: List[Dict[str, Any]] = field(default_factory=list)
    time_context: Dict[str, Any] = field(default_factory=dict)
    related_slices: List[Dict[str, Any]] = field(default_factory=list)
    related_events: List[Dict[str, Any]] = field(default_factory=list)
    vulnerability_reports: List[Dict[str, Any]] = field(default_factory=list)
    active_learning_triggered: bool = False
    dialog_history: List[Dict[str, str]] = field(default_factory=list)
