# -*- coding: utf-8 -*-
"""系统监控 — 类型定义（L1 定义层）

从 L4_0_engines.infra.monitoring 下沉的纯数据类型，包含：
  - MetricSnapshot: 指标快照
  - ComponentHealth: 组件健康状态
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class MetricSnapshot:
    name: str
    value: float
    unit: str = ""
    timestamp: float = field(default_factory=time.time)


from common.L1_0_definitions.types.safety.health_recovery_types import ComponentHealth


# 域前缀别名 — 消除与 safety/health_recovery_types 的命名歧义
InfraComponentHealth = ComponentHealth
