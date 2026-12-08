# -*- coding: utf-8 -*-
"""马尔可夫链类型 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.types.markov 下沉的纯数据类型，包含：
  - SpeculativeCheckpoint: 推测执行检查点
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


@dataclass
class SpeculativeCheckpoint:
    state_vector: Any = None
    matrix_snapshot: Optional[Any] = None
    branch_address: int = 0
    predicted_taken: bool = False
    timestamp: float = field(default_factory=time.time)
