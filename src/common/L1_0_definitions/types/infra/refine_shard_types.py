# -*- coding: utf-8 -*-
"""细化分片 — 类型定义（L1 定义层）

从 L4_0_engines.infra.refine.shard 下沉的纯数据类型，包含：
  - ChunkMeta: 分片元数据
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChunkMeta:
    chunk_id: int
    file_name: str
    size_bytes: int
    shape: tuple
    dtype: str
    hash: str
    name: str = ""
