# -*- coding: utf-8 -*-
"""权重存储层 — 类型定义（L1 定义层）

从 L4_0_engines.infra.storage.layer 下沉的纯数据类型，包含：
  - WeightMeta: 权重元数据
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class WeightMeta:
    name: str
    version: str
    path: str
    format: str
    shape: Optional[List[int]]
    dtype: Optional[str]
    hash: str
    timestamp: float
    arch: Optional[str] = None
    step: Optional[int] = None
    loss: Optional[float] = None
