# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict


@dataclass
class HealthReportL210:
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    memory_percent: float = 0.0
    disk_free_gb: float = 0.0
    disk_percent: float = 0.0
    model_loaded: bool = False
    model_params: int = 0
    active_sessions: int = 0
    uptime_sec: float = 0.0
    cpu_count: int = 0
    python_version: str = ""
    c4_systems: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "system": {
                "cpu_percent": round(self.cpu_percent, 1),
                "memory_mb": round(self.memory_mb, 1),
                "memory_percent": round(self.memory_percent, 1),
                "disk_free_gb": round(self.disk_free_gb, 2),
                "disk_percent": round(self.disk_percent, 1),
                "cpu_count": self.cpu_count,
                "python": self.python_version,
            },
            "model": {
                "loaded": self.model_loaded,
                "params": self.model_params,
                "active_sessions": self.active_sessions,
            },
            "uptime_sec": round(self.uptime_sec, 1),
            "c4_systems": self.c4_systems,
        }

    @property
    def status(self) -> str:
        if self.memory_percent > 90 or self.cpu_percent > 95:
            return "critical"
        if self.memory_percent > 80 or self.cpu_percent > 85:
            return "warning"
        return "healthy"


# [Phase 6.5 P3 P4 T3b] 别名兼容：check.py 导入 HealthReport
# 实际类名为 HealthReportL210
HealthReport = HealthReportL210

