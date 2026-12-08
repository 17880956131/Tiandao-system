"""ModuleHealthReporter — 统一错误收集与上报系统

替代全仓 100+ 处 `except Exception: pass` 静默吞噬模式。

功能:
  1. 错误漏斗: 所有 try/except → 统一记录 (module + method + traceback)
  2. 健康仪表盘: get_health_report() → 按模块/方法/严重性分组
  3. 静默阈值告警: 单模块 >5次静默错误 → 自动告警
  4. 自修复触发: 检测到特定模式 → 调用 SelfHealingEngine

用法:
  from common.L5_0_core.module_health_reporter import get_health_reporter, safe_call
  hr = get_health_reporter()
  result = safe_call("VisionEncoder", "encode", lambda: ve.encode(img))
"""
from common.L3_0_base import BaseModule
import time, sys, traceback, logging, threading
import heapq
from typing import Any, Callable, Dict, List, Optional
from collections import defaultdict, deque

from ._types import ErrorRecord


from common.L3_0_base.base.health.tracker import ModuleHealthReporter  # [P1-cleanup] 去重: 从 canonical 位置导入


_HR: Optional[ModuleHealthReporter] = None


def get_health_reporter() -> ModuleHealthReporter:
    global _HR
    if _HR is None:
        _HR = ModuleHealthReporter()
    return _HR


def safe_call(module: str, method: str, func: Callable,
              *args, severity: str = "WARNING",
              default: Any = None,
              heal_hint: str = "",
              **kwargs) -> Any:
    """统一安全调用: 自动捕获+记录+可带回退值"""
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
    """统一安全初始化: import + 实例化, 全程记录"""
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
