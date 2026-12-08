# -*- coding: utf-8 -*-
"""知识 API 端点注册器 — 类型定义（L1 定义层）

从 L4_0_engines.knowledge.api.endpoint.registry 下沉的纯数据类型，包含：
  - EndpointEntry: API 端点条目
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class EndpointEntry:
    path: str
    methods: List[str]
    handler_name: str
    description: str = ""
    group: str = ""
    config: Dict[str, Any] = field(default_factory=dict)
    auth: bool = False
    rate_limit: bool = False
    rate_limit_rps: int = 0
    enabled: bool = True
    handler_fn: Optional[Callable] = None
    registered_at: float = 0.0
