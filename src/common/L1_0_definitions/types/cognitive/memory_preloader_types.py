# -*- coding: utf-8 -*-
"""记忆预加载器 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.memory.preloader 下沉的纯数据类型，包含：
  - MemoryReport: 记忆加载报告
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class MemoryReport:
    memory_count: int = 0
    memory_avg_energy: float = 0.0
    kg_nodes: int = 0
    kg_edges: int = 0
    state_tick: int = 0
    state_restored: bool = False
    knowledge_db_rows: int = 0
    errors: List = field(default_factory=list)
