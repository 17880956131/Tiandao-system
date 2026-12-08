# -*- coding: utf-8 -*-
"""时序知识增强器 — 类型定义（L1 定义层）

从 L4_0_engines.knowledge.temporal.knowledge.enhancer 下沉的纯数据类型，包含：
  - ValidityReport: 有效性报告
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ValidityReport:
    entity: str
    is_valid: bool
    is_expired: bool
    valid_window: Any = None
    confidence_decayed: float = 0.0
    original_confidence: float = 0.0
    recommendation: str = ""
