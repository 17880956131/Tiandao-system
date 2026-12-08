# -*- coding: utf-8 -*-
"""视觉感知适配器 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.perception.adapters.visual 下沉的纯数据类型，包含：
  - VisualPerceptionResult: 视觉感知完整结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class VisualPerceptionResult:
    frame_shape: Tuple[int, int, int]
    detection_count: int
    objects: List[Any]
    latency_ms: float
    concepts: List[Tuple[str, float]] = field(default_factory=list)
    wave_values: List[Dict[str, Any]] = field(default_factory=list)
