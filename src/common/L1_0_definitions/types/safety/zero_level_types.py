# -*- coding: utf-8 -*-
"""零级用户权限 — 类型定义（L1 定义层）

从 L4_0_engines.safety.permissions.zero.level.users 下沉的纯数据类型，包含：
  - UserTier: 用户等级枚举
  - ZeroLevelUser: 零级用户数据
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict


class UserTier(Enum):
    ZERO = 0
    BASIC = 1
    PRO = 2
    ENTERPRISE = 3
    ADMIN = 4


@dataclass
class ZeroLevelUser:
    user_id: str
    username: str
    email: str
    phone: str = ""
    registration_ip: str = "unknown"
    registration_device: str = ""
    registered_at: float = field(default_factory=time.time)
    total_draws: int = 0
    total_analyzes: int = 0
    total_queries: int = 0
    storage_used_mb: float = 0.0
    last_active: float = field(default_factory=time.time)
    daily_draws: int = 0
    daily_analyzes: int = 0
    daily_queries: int = 0
    daily_api_calls: int = 0
    daily_reset_date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    is_active: bool = True
    is_banned: bool = False
    ban_reason: str = ""
    violation_count: int = 0
    preferences: Dict = field(default_factory=dict)
