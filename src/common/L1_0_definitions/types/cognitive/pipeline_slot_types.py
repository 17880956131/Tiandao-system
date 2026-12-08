# -*- coding: utf-8 -*-
"""频率适配器 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.pipeline.frequency.adapter 下沉的纯数据类型，包含：
  - PipelineSlot: 管道槽位
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PipelineSlot:
    name: str
    declared_hz: float = 5.0
    current_hz: float = 5.0
    min_hz: float = 0.1
    max_hz: float = 100.0
    steps: List[Dict[Any, Any]] = field(default_factory=list)
    run_count: int = 0
    total_ms: float = 0.0
    last_run: float = 0.0
    enabled: bool = True
