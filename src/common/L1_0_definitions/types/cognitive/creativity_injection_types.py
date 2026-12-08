# -*- coding: utf-8 -*-
"""创意意识桥接 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.integrations.bridges.creativity.consciousness 下沉的纯数据类型，包含：
  - CreativeInjection: 创意注入
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CreativeInjection:
    source: str
    vector: Any
    confidence: float
    label: str
    timestamp: float = field(default_factory=time.time)
