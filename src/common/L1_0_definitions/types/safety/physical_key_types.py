# -*- coding: utf-8 -*-
"""物理密钥 — 类型定义（L1 定义层）

从 L4_0_engines.safety.permissions.physical_key 下沉的纯数据类型，包含：
  - PhysicalKey: 物理密钥
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class PhysicalKey:
    key_id: str
    serial_number: str
    public_key: bytes
    user_id: Any = None
    is_active: bool = True
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    key_level: Any = None
    hardware_id: 'Any' = None
    permissions: 'Any' = None


# 域前缀别名 — 消除与 security_types 的命名歧义
SafetyPhysicalKey = PhysicalKey
