# -*- coding: utf-8 -*-
"""实时安全监控 — 类型定义（L1 定义层）

从 L4_0_engines.safety.real.time.security 下沉的纯数据类型，包含：
  - EntityType: 实体类型枚举
  - SecurityEntity: 安全实体
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import List


class EntityType(Enum):
    USER = "user"
    SESSION = "session"
    TOOL = "tool"
    AGENT = "agent"
    WORKFLOW = "workflow"
    DATA = "data"
    PERMISSION = "permission"
    description = 'description'
    name = 'name'
    properties = 'properties'


# 域前缀别名 — 消除与 simulation/engine_types 的命名歧义（Enum vs dataclass）
SecurityEntityType = EntityType


@dataclass
class SecurityEntity:
    entity_id: str
    entity_type: EntityType
    fingerprint: str
    created_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    trust_score: float = 1.0
    risk_flags: List[str] = field(default_factory=list)
    behavior_history: deque = field(default_factory=lambda: deque(maxlen=100))
