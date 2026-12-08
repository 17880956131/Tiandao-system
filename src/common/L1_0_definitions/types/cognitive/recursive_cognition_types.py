# -*- coding: utf-8 -*-
"""递归认知状态 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.recursive.cognition.states 下沉的纯数据类型，包含：
  - CognitiveProcessState: 认知过程状态枚举
  - RecursiveCognitiveState: 递归认知状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class CognitiveProcessState(str, Enum):
    PERCEPTION = "PERCEPTION"
    UNDERSTANDING = "UNDERSTANDING"
    SELF_MIRRORING = "SELF_MIRRORING"
    REFLECTION = "REFLECTION"
    CONTRADICTION_CHECK = "CONTRADICTION_CHECK"
    SELF_CORRECTION = "SELF_CORRECTION"
    PLANNING = "PLANNING"
    EXECUTION = "EXECUTION"
    MEMORY_STORAGE = "MEMORY_STORAGE"


@dataclass
class RecursiveCognitiveState:
    process_state: CognitiveProcessState = CognitiveProcessState.PERCEPTION
    perception_data: Dict[str, Any] = field(default_factory=dict)
    understanding: Dict[str, Any] = field(default_factory=dict)
    self_mirror: Dict[str, Any] = field(default_factory=dict)
    reflections: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    corrections: List[str] = field(default_factory=list)
    plan: Dict[str, Any] = field(default_factory=dict)
    execution_result: Dict[str, Any] = field(default_factory=dict)
    memory_id: Optional[str] = None
