# -*- coding: utf-8 -*-
"""多边形区域门控 — 类型定义（L1 定义层）

从 L4_0_engines.vision.polygon.zone.gate 下沉的纯数据类型，包含：
  - ZoneState: 区域状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Any, List


@dataclass
class ZoneState:
    name: str
    polygon: Any = None
    inside_track_ids: List[int] = field(default_factory=list)
    entered_history: deque = field(default_factory=lambda: deque(maxlen=100))
    left_history: deque = field(default_factory=lambda: deque(maxlen=100))
    total_entered: int = 0
    total_left: int = 0
    dwell_count: int = 0
    dwell_threshold_s: float = 2.0
