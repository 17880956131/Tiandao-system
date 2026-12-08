# -*- coding: utf-8 -*-
"""安全健康恢复 — 类型定义（L1 定义层）

从 L4_0_engines.safety.guard.recovery 下沉的纯数据类型，包含：
  - HealthStatus: 健康状态枚举
  - ComponentHealth: 组件健康状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class HealthStatus(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    UNHEALTHY = "unhealthy"
    CRASHED = "crashed"
    RECOVERED = "recovered"


@dataclass
class ComponentHealth:
    name: str
    status: HealthStatus = HealthStatus.HEALTHY
    last_check: float = 0.0
    consecutive_failures: int = 0
    message: str = ""
    recovery_attempts: int = 0


# 域前缀别名 — 消除与 infra/monitoring_types 的命名歧义
SafetyComponentHealth = ComponentHealth
