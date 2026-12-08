# -*- coding: utf-8 -*-
"""动态拓扑反馈 — 类型定义（L1 定义层）

从 L5_2_services.dynamic_topology.feedback 下沉的纯数据类型，包含：
  - StepSnapshot: 单步执行快照
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class StepSnapshot:
    step: int
    loss: float
    coherence: float
    entropy: float
    concepts: int
    node_scores: Dict[str, float] = field(default_factory=dict)
