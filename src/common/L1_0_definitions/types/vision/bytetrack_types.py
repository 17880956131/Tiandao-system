# -*- coding: utf-8 -*-
"""ByteTrack 追踪器 — 类型定义（L1 定义层）

从 L4_0_engines.vision.tracking.bytetrack_wrapper 下沉的纯数据类型，包含：
  - ByteTrackTracklet: ByteTrack 追踪器状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ByteTrackTracklet:
    status: str = "NEW"
    track_id: int = -1
    bbox: Any = field(default_factory=lambda: None)
    score: float = 0.0
    class_id: int = -1
    age: int = 0
    frames_since_last_seen: int = 0
