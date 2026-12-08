# -*- coding: utf-8 -*-
"""需求引擎 — 类型定义（L1 定义层）

从 L5_0_core.demand_engine 下沉的纯数据类型，包含：
  - DemandGoal: 需求目标
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DemandGoal:
    natural_language: str
    confidence: float
    priority: int
