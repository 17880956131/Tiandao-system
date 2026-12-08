# -*- coding: utf-8 -*-
"""意识门控 — 类型定义（L1 定义层）

从 L4_1_models.transformer.variants.consciousness_gate 下沉的纯数据类型，包含：
  - ConsciousnessState: 认知状态
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ConsciousnessState:
    energy: float = 0.5
    entropy: float = 0.5
    attention: float = 0.5
    frequency_spectrum: Optional[Any] = None
