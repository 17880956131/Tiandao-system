import time
import sys
import traceback
import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
from collections import defaultdict, deque
from dataclasses import dataclass, field


_logger = logging.getLogger(__name__)
@dataclass
class ErrorRecord:
    timestamp: float
    module: str
    method: str
    error_type: str
    error_msg: str
    severity: str
    silent: bool
    _traceback: str = ""
    actual: 'Any' = None
    context: 'Any' = None
    error_id: 'Any' = None
    error_step_id: 'Any' = None
    expected: 'Any' = None


class ModuleHealthReporter:
    _instance: Optional["ModuleHealthReporter"] = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self._logger = logging.getLogger("HealthReporter")
        self._errors: deque[ErrorRecord] = deque(maxlen=500)
        self._module_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {
            "total": 0, "silent": 0, "warning": 0, "critical": 0})
        self._silent_threshold = 5
        self._healing_engine: Any = None

    def bind_healing(self, healing_engine):
        self._healing_engine = healing_engine

    def record(self, module: str, method: str, error: Exception,
               severity: str = "WARNING", silent: bool = True,
               heal_hint: str = "", obj: Any = None):
        error_type = type(error).__name__
        error_msg = str(error)[:200]
        tb_lines = traceback.format_exc(limit=3)

        record = ErrorRecord(
            timestamp=time.time(),
            module=module,
            method=method,
            error_type=error_type,
            error_msg=error_msg,
            severity=severity,
            silent=silent,
            _traceback=tb_lines if severity == "CRITICAL" else "",
        )

        with self._lock:
            self._errors.append(record)
            stats = self._module_stats[module]
            stats["total"] = (stats.get("total", 0) + 1) if isinstance(stats, dict) else 1
            if silent:
                stats["silent"] = (stats.get("silent", 0) + 1) if isinstance(stats, dict) else 1
            if severity == "CRITICAL":
                stats["critical"] = (stats.get("critical", 0) + 1) if isinstance(stats, dict) else 1
            elif severity == "WARNING":
                stats["warning"] = (stats.get("warning", 0) + 1) if isinstance(stats, dict) else 1

        if silent:
            self._logger.debug("[%s.%s] %s: %s", module, method, error_type, error_msg[:100])
        elif severity == "CRITICAL":
            self._logger.error("[CRITICAL %s.%s] %s: %s\n%s",
                               module, method, error_type, error_msg[:200], tb_lines[:500])
        else:
            self._logger.warning("[%s.%s] %s: %s", module, method, error_type, error_msg[:100])

        if self._module_stats.get(module, {}).get("silent", 0) >= self._silent_threshold:
            self._logger.error(
                "⚠️ 模块 [%s] 累积 %d 次静默错误, 超过阈值 %d",
                module, self._module_stats[module]["silent"], self._silent_threshold)

        if heal_hint and self._healing_engine:
            try:
                self._healing_engine.heal(module, method, heal_hint, error_msg, obj=obj)
            except Exception as e:
                _logger.debug("record 操作失败: %s", e)

    def get_recent_errors(self, n: int = 20) -> List[Dict]:
        with self._lock:
            recent = list(self._errors)[-n:]
        return [{
            "module": r.module, "method": r.method,
            "error_type": r.error_type, "error_msg": r.error_msg[:120],
            "severity": r.severity, "silent": r.silent,
        } for r in recent]

    def get_health_report(self) -> Dict[str, Any]:
        with self._lock:
            top_modules = sorted(
                [(m, s) for m, s in self._module_stats.items()],
                key=lambda x: (x[1].get("silent", 0) if isinstance(x[1], dict) else 0), reverse=True
            )[:15]

        total_silent = sum(
            s.get("silent", 0) for s in self._module_stats.values()
            if isinstance(s, dict))
        total_errors = len(self._errors)
        modules_with_errors = len(self._module_stats)
        over_threshold = [
            m for m, s in self._module_stats.items()
            if isinstance(s, dict) and s.get("silent", 0) >= self._silent_threshold
        ]

        return {
            "total_errors": total_errors,
            "total_silent": total_silent,
            "error_modules": modules_with_errors,
            "modules_over_threshold": over_threshold,
            "top_silent_modules": [
                {"module": m, "silent": s.get("silent", 0) if isinstance(s, dict) else 0,
                 "total": s.get("total", 0) if isinstance(s, dict) else 0}
                for m, s in top_modules
            ],
            "recent": self.get_recent_errors(10),
        }

    def print_health(self):
        report = self.get_health_report()
        print(f"\n{'='*55}")
        print(f"  模块健康报告")
        print(f"{'='*55}")
        print(f"  总错误: {report['total_errors']}  "
              f"静默: {report['total_silent']}  "
              f"模块: {report['error_modules']}")
        if report["modules_over_threshold"]:
            print(f"  ⚠️ 超阈值模块: {report['modules_over_threshold']}")
        if report["top_silent_modules"]:
            print(f"\n  Top 静默错误模块:")
            for m in report["top_silent_modules"][:8]:
                print(f"    {m['module']}: {m['silent']} silent / {m['total']} total")
        print(f"{'='*55}\n")


_HR: Optional[ModuleHealthReporter] = None


def get_health_reporter() -> ModuleHealthReporter:
    global _HR
    if _HR is None:
        _HR = ModuleHealthReporter()
    return _HR


def track(module: str, method: str, e: Exception,
          severity: str = "WARNING", heal_hint: str = ""):
    get_health_reporter().record(module, method, e, severity=severity, heal_hint=heal_hint)


def safe_call(module: str, method: str, func: Callable,
              *args, severity: str = "WARNING",
              default: Any = None,
              heal_hint: str = "",
              **kwargs) -> Any:
    hr = get_health_reporter()
    try:
        return func(*args, **kwargs)
    except Exception as e:
        hr.record(module, method, e, severity=severity,
                  silent=(severity != "CRITICAL"), heal_hint=heal_hint)
        return default


def safe_init(module: str, class_path: str,
              *args, severity: str = "WARNING",
              heal_hint: str = "",
              **kwargs) -> Optional[Any]:
    hr = get_health_reporter()
    try:
        parts = class_path.rsplit(".", 1)
        if len(parts) == 2:
            pkg, cls_name = parts
            import importlib
            mod = importlib.import_module(pkg)
            cls = getattr(mod, cls_name)
        else:
            cls = __import__(class_path, fromlist=[class_path.split(".")[-1]])
        instance = cls(*args, **kwargs)
        return instance
    except Exception as e:
        hr.record(module, f"init({class_path})", e, severity=severity,
                  silent=(severity != "CRITICAL"), heal_hint=heal_hint)
        return None