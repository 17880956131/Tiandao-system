# -*- coding: utf-8 -*-
"""遗传隔离评估器 — 类型定义（L1 定义层）

从 L4_0_engines.evolution.genetic.isolation.evaluator 下沉的纯数据类型，包含：
  - OffspringDescriptor: 后代描述符
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class OffspringDescriptor:
    offspring_id: str = ""
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)
    dna: Dict[str, Any] = field(default_factory=dict)
    code: str = ""
    language: str = "python"
    expected_behavior: str = ""
    max_runtime_ms: float = 10000.0
    max_memory_mb: int = 128
    entrypoint: str = "main"
