# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class TimeChunkMeta:
    chunk_id: int
    file_name: str
    size_bytes: int
    total_size_mb: float
    param_names: List[str]
    hash: str
    created_at: str


@dataclass
class WindowMeta:
    window_id: str
    window_type: str
    window_start: str
    window_end: str
    total_chunks: int = 0
    total_size_mb: float = 0.0
    chunks: List[TimeChunkMeta] = field(default_factory=list)
    source: str = ""
    module_name: str = ""
