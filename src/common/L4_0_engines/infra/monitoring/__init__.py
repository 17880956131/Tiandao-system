# -*- coding: utf-8 -*-
"""Monitor — 系统运行监控

收集: 模块状态、内存占用、CPU使用、磁盘I/O、tick计数。
通过 module_integration.yaml 的 init_priority=3 在启动序列中早期加载。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.infra.monitoring_types import (
    MetricSnapshot,
    ComponentHealth,
)

logger = logging.getLogger("Monitor")


class Monitor(BaseModule):
    def __init__(self, interval_seconds: float = 5.0):
        self._interval = min(max(interval_seconds, 1.0), 300.0)
        self._metrics: Dict[str, List[MetricSnapshot]] = {}
        self._health: Dict[str, ComponentHealth] = {}
        self._callbacks: Dict[str, List[Callable]] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._tick_count = 0
        self._start_time = 0.0

    def start(self):
        if self._running:
            return
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("系统监控已启动, 间隔=%.1fs", self._interval)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        while self._running:
            self.collect()
            time.sleep(self._interval)

    def collect(self) -> Dict[str, Any]:
        self._tick_count += 1
        snapshot = {
            "tick": self._tick_count,
            "uptime": time.time() - self._start_time,
            "timestamp": time.time(),
        }

        try:
            import os
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                snapshot["cpu_percent"] = 0.0
                snapshot["memory_percent"] = float(_st[2]) if _st else 0.0
                snapshot["memory_available_mb"] = round(
                    (_st[1] / (1024 * 1024)), 1) if _st else 0.0
            else:
                import psutil
                snapshot["cpu_percent"] = psutil.cpu_percent(interval=0.1)
                mem = psutil.virtual_memory()
                snapshot["memory_percent"] = mem.percent
                snapshot["memory_available_mb"] = round(
                    mem.available / (1024 * 1024), 1)
        except ImportError as e:
            logger.debug("collect 执行失败: %s", e)
        except Exception as e:
            logger.warning("collect 执行失败: %s", e)

        for key, val in snapshot.items():
            self.record("system." + key, float(val))

        self._notify("collect", snapshot)
        return snapshot

    def record(self, metric_name: str, value: float, unit: str = ""):
        snap = MetricSnapshot(name=metric_name, value=value, unit=unit)
        if metric_name not in self._metrics:
            self._metrics[metric_name] = []
        self._metrics[metric_name].append(snap)
        if len(self._metrics[metric_name]) > 1000:
            self._metrics[metric_name] = self._metrics[metric_name][-500:]

    def get_metric(self, metric_name: str,
                    last_n: int = 10) -> List[float]:
        entries = self._metrics.get(metric_name, [])
        return [e.value for e in entries[-last_n:]]

    def register_health(self, component_name: str):
        self._health[component_name] = ComponentHealth(
            name=component_name, last_check=time.time())

    def update_health(self, component_name: str, status: str,
                       message: str = ""):
        if component_name in self._health:
            self._health[component_name].status = status
            self._health[component_name].last_check = time.time()
            self._health[component_name].message = message
        else:
            self._health[component_name] = ComponentHealth(
                name=component_name, status=status, message=message)

    def on(self, event: str, callback: Callable):
        self._callbacks.setdefault(event, []).append(callback)

    def _notify(self, event: str, data: Any):
        for cb in self._callbacks.get(event, []):
            try:
                cb(data)
            except Exception as e:
                logger.warning("_notify 执行失败: %s", e)

    def get_health_report(self) -> Dict[str, ComponentHealth]:
        return dict(self._health)

    def get_summary(self) -> dict:
        return {
            "tick_count": self._tick_count,
            "uptime_seconds": round(
                time.time() - self._start_time, 1) if self._start_time else 0,
            "components": len(self._health),
            "metrics": len(self._metrics),
            "running": self._running,
            "healthy_count": sum(
                1 for h in self._health.values() if h.status == "healthy"),
            "unhealthy_count": sum(
                1 for h in self._health.values() if h.status == "unhealthy"),
        }


_monitor_instance: Optional[Monitor] = None
_lock = threading.Lock()


def get_monitor(interval: float = 5.0) -> Monitor:
    global _monitor_instance
    if _monitor_instance is None:
        with _lock:
            if _monitor_instance is None:
                _monitor_instance = Monitor(interval)
                _monitor_instance.start()
    return _monitor_instance


__all__ = ["Monitor", "MetricSnapshot", "ComponentHealth", "get_monitor"]
