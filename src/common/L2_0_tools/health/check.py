# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import time
from typing import Any, Dict

from common.L2_0_tools.tools_core.tool_base import ToolBase
from .report import HealthReport


class HealthCheck(ToolBase):
    def __init__(self):
        super().__init__()
        self._start_time = time.time()
        self._model: Any = None
        self._model_params = 0
        self._sessions = 0
        self._c4_status: Dict[str, Dict[str, Any]] = {}

    def bind_model(self, model: Any, param_count: int = 0):
        self._model = model
        self._model_params = param_count

    def set_sessions(self, count: int):
        self._sessions = count

    def update_c4_status(self, system_name: str, status: Dict[str, Any]):
        self._c4_status[system_name] = status

    def check(self) -> HealthReport:
        cpu = self._get_cpu()
        mem = self._get_memory()
        disk = self._get_disk()

        try:
            import sys
            py_ver = sys.version.split()[0]
        except Exception:
            py_ver = "unknown"

        return HealthReport(
            cpu_percent=cpu,
            memory_mb=mem[0],
            memory_percent=mem[1],
            disk_free_gb=disk[0],
            disk_percent=disk[1],
            model_loaded=self._model is not None,
            model_params=self._model_params,
            active_sessions=self._sessions,
            uptime_sec=time.time() - self._start_time,
            cpu_count=os.cpu_count() or 1,
            python_version=py_ver,
            c4_systems=dict(self._c4_status),
        )

    def _get_cpu(self) -> float:
        try:
            import psutil
            return psutil.cpu_percent(interval=0.1)
        except ImportError:
            return 0.0

    def _get_memory(self) -> tuple:
        try:
            import psutil
            mem = psutil.virtual_memory()
            return (mem.used / (1024 * 1024), mem.percent)
        except ImportError:
            return (0.0, 0.0)

    def _get_disk(self) -> tuple:
        try:
            import psutil
            disk = psutil.disk_usage(os.getcwd())
            return (disk.free / (1024**3), disk.percent)
        except ImportError:
            return (0.0, 0.0)

    def quick_status(self) -> Dict[str, Any]:
        return self.check().to_dict()
