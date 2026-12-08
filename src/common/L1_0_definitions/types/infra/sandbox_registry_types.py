# -*- coding: utf-8 -*-
"""沙箱注册器 — 类型定义（L1 定义层）

从 L4_0_engines.infra.sandbox.registry 下沉的纯数据类型，包含：
  - RegistrationRecord: 注册记录
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class RegistrationRecord:
    plugin_id: str
    algorithm_id: str
    code_hash: str
    registered_at: str
    verification_report: Dict[str, Any] = field(default_factory=dict)
    source_generation: int = 0
    version: int = 1
    active: bool = True
