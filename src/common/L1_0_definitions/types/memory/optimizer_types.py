# -*- coding: utf-8 -*-
"""记忆优化器 — 类型定义（L1 定义层）

从 L4_0_engines.memory.optimizer 下沉的纯数据类型，包含：
  - MemoryFileInfo: 记忆文件信息
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemoryFileInfo:
    path: str
    size_bytes: int
    created_at: float
    modified_at: float
    age_hours: float
    category: str
    last_distilled_at: float = 0.0
    needs_distillation: bool = False
