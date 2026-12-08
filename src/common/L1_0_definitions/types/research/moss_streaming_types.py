# -*- coding: utf-8 -*-
"""Moss 流式处理 — 类型定义（L1 定义层）

从 L4_0_engines.research.moss.streaming 下沉的纯数据类型，包含：
  - StreamChunk: 流式数据块
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class StreamChunk:
    data: Any = None
    index: int = 0
    is_last: bool = False
    timestamp: float = field(default_factory=time.time)
