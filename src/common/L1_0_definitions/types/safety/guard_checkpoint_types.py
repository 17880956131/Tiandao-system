# -*- coding: utf-8 -*-
"""安全守护检查点 — 类型定义（L1 定义层）

从 L4_0_engines.safety.guard.checkpoint 下沉的纯数据类型，包含：
  - CheckpointSnapshot: 检查点快照
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict
import time


@dataclass
class CheckpointSnapshot:
    snapshot_id: str
    weights: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    version: int = 0
    hash: str = ""
