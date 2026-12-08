# -*- coding: utf-8 -*-
"""信息几何 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.info.geometry 下沉的纯数据类型，包含：
  - GeodesicPath: 测地线路径
  - CognitiveTransition: 认知跃迁
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List


@dataclass
class GeodesicPath:
    start_point: Any
    end_point: Any
    path: Any
    step_length: float
    total_steps: int
    velocity: Any
    curvature: float


@dataclass
class CognitiveTransition:
    step: int
    kl_divergence: float
    is_transition: bool
    state_before: Any
    state_after: Any
    significance: float
    notes: List[str] = field(default_factory=list)
