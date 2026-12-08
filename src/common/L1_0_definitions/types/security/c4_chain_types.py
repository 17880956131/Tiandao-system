# -*- coding: utf-8 -*-
"""C4 安全链 — 类型定义（L1 定义层）

从 L5_2_services.c4.security.chain 下沉的纯数据类型，包含：
  - SecurityEvent: 安全事件
  - ChainDecision: 链决策
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class SecurityEvent:
    source: str
    event_type: str
    severity: str
    timestamp: float = field(default_factory=time.time)
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChainDecision:
    action: str
    reason: str
    source_system: str
    confidence: float
    evidence: List[str] = field(default_factory=list)
