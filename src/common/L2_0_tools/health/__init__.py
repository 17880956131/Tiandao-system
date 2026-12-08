# -*- coding: utf-8 -*-
"""health 子包

[Phase 6.5 P3 P4 T3] 统一导出：
- HealthCheck ← check.py
- SystemMonitor ← common.L2_0_tools.system_monitor
- StructuredLogger ← common.L2_0_tools.structured_logger
- HealthReport ← report.py（HealthReportL210 别名）

旧路径 tiandao.toolkit.system_health 经 conftest 映射到本包，
导出后 from ...health import HealthCheck 即可正常工作。
"""
from common.L2_0_tools.health.check import HealthCheck  # noqa: F401
from common.L2_0_tools.health.report import HealthReport  # noqa: F401
from common.L2_0_tools.system_monitor import SystemMonitor  # noqa: F401
from common.L2_0_tools.structured_logger import StructuredLogger  # noqa: F401

__all__ = ["HealthCheck", "HealthReport", "SystemMonitor", "StructuredLogger"]
