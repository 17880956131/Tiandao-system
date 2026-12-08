# -*- coding: utf-8 -*-
"""天殿索引器 — 类型定义（L1 定义层）

从 L4_0_engines.infra.indexing.palace_indexer 下沉的纯数据类型，包含：
  - ScopedSearchResult: 限定域搜索结果
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ScopedSearchResult:
    drawer: Any = None
    score: float = 0.0
    match_type: str = "semantic"
    context_preview: str = ""
