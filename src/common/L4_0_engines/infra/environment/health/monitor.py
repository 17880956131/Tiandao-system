from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import os
import shutil
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError as e:
    logger.debug("monitor 执行失败: %s", e)
    _HAS_PSUTIL = False


class EnvironmentHealthMonitor(BaseModule):
    def __init__(self,
                 cpu_threshold: float = 85.0,
                 memory_threshold: float = 85.0,
                 disk_threshold_gb: float = 2.0,
                 disk_path: Optional[str] = None,
                 error_rate_threshold: float = 0.05,
                 error_window: int = 100):
        self.cpu_threshold = max(10.0, min(100.0, cpu_threshold))
        self.memory_threshold = max(10.0, min(100.0, memory_threshold))
        self.disk_threshold_gb = max(0.1, disk_threshold_gb)
        self.disk_path = disk_path or os.getcwd()
        self.error_rate_threshold = error_rate_threshold
        self.error_window = error_window

        self._error_count = 0
        self._operation_count = 0
        self._last_check_time = 0.0
        self._health_history: list = []
        self._in_survival_mode = False
        self._survival_triggered_at: Optional[float] = None
        self._maintenance_actions: list = []

    def get_health(self) -> float:
        self._last_check_time = time.time()

        if not _HAS_PSUTIL:
            return 0.8

        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                cpu = 0.0
                mem_pct = float(_st[2]) if _st else 0.0
            else:
                cpu = psutil.cpu_percent(interval=0.1)
                mem_pct = psutil.virtual_memory().percent
            disk_info = shutil.disk_usage(self.disk_path)
        except Exception as e:
            logger.debug("health probe failed: %s", e)
            return self._health_history[-1] if self._health_history else 0.5

        cpu_health = max(0.0, 1.0 - cpu / self.cpu_threshold)
        mem_health = max(0.0, 1.0 - mem_pct / self.memory_threshold)
        disk_free_gb = disk_info.free / (1024 ** 3)
        disk_health = max(0.0, min(1.0, disk_free_gb / self.disk_threshold_gb))

        error_rate = self._error_count / max(self._operation_count, 1)
        error_health = max(0.0, 1.0 - error_rate / self.error_rate_threshold)

        health = 0.30 * cpu_health + 0.25 * mem_health + 0.25 * disk_health + 0.20 * error_health
        health = max(0.0, min(1.0, health))

        self._health_history.append(health)
        if len(self._health_history) > 50:
            self._health_history = self._health_history[-30:]

        was_survival = self._in_survival_mode
        if health < 0.3:
            self._in_survival_mode = True
            if not was_survival:
                self._survival_triggered_at = time.time()
                logger.warning("entering survival mode: health=%.3f cpu=%.1f%% mem=%.1f%% disk_free=%.1fGB",
                               health, cpu, mem.percent, disk_free_gb)
        elif health > 0.6 and was_survival:
            self._in_survival_mode = False
            duration = time.time() - (self._survival_triggered_at or time.time())
            logger.info("survival mode cleared: health=%.3f duration=%.1fs", health, duration)

        return health

    def get_health_cached(self, max_age: float = 2.0) -> float:
        age = time.time() - self._last_check_time
        if (self._health_history and age < max_age):
            return self._health_history[-1]
        return self.get_health()

    def record_error(self) -> None:
        self._error_count += 1
        self._operation_count += 1
        if self._operation_count > self.error_window * 2:
            self._error_count = max(0, self._error_count - 1)
            self._operation_count = max(1, self._operation_count - 1)

    def record_success(self) -> None:
        self._operation_count += 1
        if self._operation_count > self.error_window * 2:
            self._error_count -= 1 if self._error_count > 0 else 0
            self._operation_count = max(1, self._operation_count - 1)

    def get_raw_metrics(self) -> Dict[str, Any]:
        if not _HAS_PSUTIL:
            return {'available': False}
        try:
            cpu = psutil.cpu_percent(interval=0.05)
            mem = psutil.virtual_memory()
            disk_info = shutil.disk_usage(self.disk_path)
            return {
                'available': True,
                'cpu_percent': cpu,
                'memory_percent': mem.percent,
                'memory_available_mb': mem.available / (1024 ** 2),
                'memory_total_mb': mem.total / (1024 ** 2),
                'disk_free_gb': disk_info.free / (1024 ** 3),
                'disk_total_gb': disk_info.total / (1024 ** 3),
                'disk_percent': disk_info.used / disk_info.total * 100,
                'error_rate': self._error_count / max(self._operation_count, 1),
                'error_count': self._error_count,
                'operation_count': self._operation_count,
                'in_survival_mode': self._in_survival_mode,
                'timestamp': time.time(),
            }
        except Exception as e:
            logger.debug("get_raw_metrics 执行失败: %s", e)
            return {'available': False, 'error': 'probe failed'}

    def run_maintenance(self) -> Dict[str, Any]:
        actions = []
        try:
            temps = [os.environ.get('TEMP', ''), os.environ.get('TMP', ''),
                     '/tmp', os.path.join(os.getcwd(), 'tmp')]
            cleaned_bytes = 0
            for t in temps:
                if not t or not os.path.isdir(t):
                    continue
                for root, dirs, files in os.walk(t, topdown=False):
                    for f in files:
                        if f.startswith('offspring_') or f.startswith('exec_'):
                            try:
                                fp = os.path.join(root, f)
                                sz = os.path.getsize(fp)
                                os.remove(fp)
                                cleaned_bytes += sz
                            except OSError as e:
                                logger.warning("run_maintenance 执行失败: %s", e)
            if cleaned_bytes > 0:
                actions.append(f"cleaned {cleaned_bytes / 1024:.1f} KB temp offspring files")
        except Exception as e:
            logger.debug("maintenance sweep error: %s", e)

        self._error_count = max(0, self._error_count - 1)
        self._operation_count = max(1, self._operation_count - 1)

        actions.append("reset error counters")
        self._maintenance_actions.append({'time': time.time(), 'actions': actions})

        logger.info("maintenance: %s", '; '.join(actions))
        return {'actions': actions, 'in_survival_mode': self._in_survival_mode}

    @property
    def in_survival_mode(self) -> bool:
        return self._in_survival_mode

    @property
    def survival_mode_duration(self) -> float:
        if not self._in_survival_mode or not self._survival_triggered_at:
            return 0.0
        return time.time() - self._survival_triggered_at

    def get_survival_report(self) -> Dict[str, Any]:
        return {
            'in_survival_mode': self._in_survival_mode,
            'triggered_at': self._survival_triggered_at,
            'duration_seconds': self.survival_mode_duration,
            'health_history': self._health_history[-10:] if self._health_history else [],
            'maintenance_count': len(self._maintenance_actions),
            'last_maintenance': self._maintenance_actions[-1] if self._maintenance_actions else None,
        }
