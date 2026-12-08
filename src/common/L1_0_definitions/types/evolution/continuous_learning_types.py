# -*- coding: utf-8 -*-
"""持续学习器 — 类型定义（L1 定义层）

从 L4_0_engines.evolution.continuous.learner 下沉的纯数据类型，包含：
  - LearningTrace: 单次学习记录
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class LearningTrace:
    concept: str
    timestamp: float
    source: str
    visual: Dict[str, Any] = field(default_factory=dict)
    tactile: Dict[str, Any] = field(default_factory=dict)
    force: Dict[str, Any] = field(default_factory=dict)
    outcome: str = "unknown"
    success: bool = False
    wave_updated: bool = False
    kg_updated: bool = False
    episode_stored: bool = False
    causal_linked: bool = False
    summary: str = ""
