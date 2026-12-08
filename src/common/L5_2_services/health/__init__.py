# -*- coding: utf-8 -*-
"""健康监测服务包（[P437B-优化点4] 系统级健康监测与自动诊断）"""
from common.L5_2_services.health.monitor import (
    SystemHealthMonitor,
    get_health_monitor,
)

__all__ = ["SystemHealthMonitor", "get_health_monitor"]
