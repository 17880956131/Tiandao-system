# -*- coding: utf-8 -*-
"""知识图谱主动探索 — 类型定义（L1 定义层）

从 L4_0_engines.knowledge.graph.kg.active.explorer 下沉的纯数据类型，包含：
  - SearchAction: 搜索行动
  - SearchResult: 搜索结果
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SearchAction:
    action_type: str
    query: str
    reason: str
    priority: float = 0.5


@dataclass
class KGSearchResult:
    action: SearchAction
    raw_text: str = ""
    extracted_triples: List[Tuple[str, str, str]] = field(default_factory=list)
    source_url: str = ""
    timestamp: float = field(default_factory=time.time)
