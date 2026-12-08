# -*- coding: utf-8 -*-
"""SpatialClaw 内核 — 类型定义（L1 定义层）

从 L4_0_engines.research.spatialclaw.kernel 下沉的纯数据类型，包含：
  - KernelState: 内核状态快照
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple


@dataclass
class KernelState:
    step: int = 0
    results: List[Any] = field(default_factory=list)
    frame_shape: Tuple = ()
    n_primitives_available: int = 0
    n_primitives_executed: int = 0
