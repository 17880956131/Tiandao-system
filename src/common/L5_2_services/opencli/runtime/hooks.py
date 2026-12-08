# -*- coding: utf-8 -*-
"""OpenCLI Hooks 生命周期总线 — 全局单例 + handler隔离try/catch

OpenCLI (Chrome DevTools CLI 框架) 核心可迁移设计模式:
  - globalThis.__opencli_hooks__ 全局单例
  - 每个handler独立 try/catch — 一个失败不影响其他
  - 三个核心事件: onStartup / onBeforeExecute / onAfterExecute
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.opencli.hook_types import HookEvent

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple


class LifecycleHookBus(BaseModule):
    """OpenCLI hooks 系统 — 全局单例 + handler隔离try/catch"""

    _instance: Optional['LifecycleHookBus'] = None

    def __init__(self):
        self._handlers: Dict[str, List[Tuple[Callable, Any]]] = defaultdict(list)
        self._execution_count = 0
        self._error_count = 0

    @classmethod
    def get_instance(cls) -> 'LifecycleHookBus':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def on(self, event: HookEvent, handler: Callable,
           key: Any = None) -> Callable:
        key = key or id(handler)
        self._handlers[event.value].append((handler, key))
        return lambda: self._off(event, key)

    def _off(self, event: HookEvent, key: Any):
        self._handlers[event.value] = [
            (h, k) for h, k in self._handlers[event.value] if k != key
        ]

    def emit(self, event: HookEvent, context: dict = None) -> bool:
        context = context or {}
        self._execution_count += 1

        for handler, _ in self._handlers.get(event.value, []):
            try:
                result = handler(context)
                if result is False:
                    return False
            except Exception as e:
                self._error_count += 1
                pass
        return True

    def emit_before(self, module_name: str, **kwargs) -> bool:
        return self.emit(HookEvent.ON_BEFORE_EXECUTE, {
            "module": module_name, "kwargs": kwargs,
        })

    def emit_after(self, module_name: str, result: Any = None,
                   error: Exception = None, **kwargs) -> bool:
        return self.emit(HookEvent.ON_AFTER_EXECUTE, {
            "module": module_name, "result": result,
            "error": error, "kwargs": kwargs,
        })

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "handlers": {k: len(v) for k, v in self._handlers.items()},
            "executions": self._execution_count,
            "errors": self._error_count,
        }
