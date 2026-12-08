# -*- coding: utf-8 -*-
"""好奇心引擎 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.curiosity.engine 下沉的纯数据类型，包含：
  - CuriosityState: 好奇心状态
"""
from __future__ import annotations
from typing import Any  # p1-cleanup auto

from dataclasses import dataclass


@dataclass
class CuriosityState:
    novelty_score: float
    entropy_trend: float
    exploration_drive: float
    attention_focus: float
    history_size: int
    exploration_bonus: 'Any' = None
    learning_progress: 'Any' = None
    prediction_error: 'Any' = None
    surprise_level: 'Any' = None
