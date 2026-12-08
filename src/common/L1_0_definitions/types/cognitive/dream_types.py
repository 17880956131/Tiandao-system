# -*- coding: utf-8 -*-
"""梦境时间模型 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.dream.time.model 下沉的纯数据类型，包含：
  - DreamState: 梦境状态快照
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DreamState:
    dream_time_ratio: float
    subjective_minutes: float
    subjective_hours: float
    subjective_years: float
    neural_density: float
    lucidity: float
    exploration_depth: int
    n_concepts_before: int
    n_concepts_after: int
    coherence_before: float
    coherence_after: float
