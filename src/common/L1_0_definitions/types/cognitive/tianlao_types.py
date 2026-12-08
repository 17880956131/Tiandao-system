# -*- coding: utf-8 -*-
"""天牢隔离室 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.isolation_layer.isolation.chamber 下沉的纯数据类型，包含：
  - ChamberInmate: 隔离室囚犯
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ChamberInmate:
    inmate_id: str = ""
    code: str = ""
    language: str = "python"
    source: str = "unknown"
    threat_level: int = 0
    max_runtime_ms: float = 30000.0
    max_memory_mb: int = 256
    net_allowed: bool = False
    allow_hosts: List[str] = field(default_factory=list)
    ssh_key_required: bool = False
    created_at: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
