# -*- coding: utf-8 -*-
"""
统一异常处理器

消除项目中 235 处重复的 `except Exception: import traceback; _logger.debug(...)` 模式。

提供两种使用方式:
  1. 实例方法 safe_execute(fn, ...)
  2. 装饰器 @safe_run(...)
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import traceback
from functools import wraps
from typing import Any, Callable, Optional


class ExceptionHandler(ToolBase):
    """统一异常处理器 — 替换项目中重复的异常处理模式"""

    def __init__(
        self,
        logger: logging.Logger,
        context: str = "",
        log_level: int = logging.DEBUG,
        max_traceback: int = 120,
    ):
        self._logger = logger
        self._context = context
        self._log_level = log_level
        self._max_traceback = max_traceback

    def handle(self, exception: Exception, operation: str = "") -> None:
        """记录异常（静默模式）"""
        tb = traceback.format_exc()[-self._max_traceback:]
        label = f"[{self._context}] " if self._context else ""
        self._logger.log(self._log_level, '%s跳过: %s', label, tb)

    def safe_execute(
        self,
        func: Callable,
        default_return: Any = None,
        operation: str = "",
    ) -> Any:
        """安全执行函数，异常时返回默认值并记录日志"""
        try:
            return func()
        except Exception as e:
            self.handle(e, operation or getattr(func, '__name__', 'unknown'))
            return default_return

    # ── 兼容旧代码的快捷方法 ──

    @classmethod
    def skip_on_error(cls, logger: logging.Logger, context: str = "") -> "ExceptionHandler":
        """创建与旧模式兼容的异常处理器（DEBUG 级别，"跳过"前缀）"""
        return cls(logger=logger, context=context, log_level=logging.DEBUG, max_traceback=120)

    @classmethod
    def warn_on_error(cls, logger: logging.Logger, context: str = "") -> "ExceptionHandler":
        """创建 WARNING 级别的异常处理器"""
        return cls(logger=logger, context=context, log_level=logging.WARNING, max_traceback=120)


# ── 装饰器（无状态、无参数时的便捷写法） ──

def safe_run(
    default_return: Any = None,
    logger: Optional[logging.Logger] = None,
    operation: str = "",
):
    """安全执行装饰器 — 适用于实例方法（需要 self._eh 或 cls._eh 存在）

    用法:
        class MyClass:
            def __init__(self):
                self._eh = ExceptionHandler(logger, "MyClass")

            @safe_run(default_return=None, operation="load_data")
            def load_data(self, path):
                ...
    """

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 尝试从 self/cls 获取异常处理器
            handler = None
            if args:
                first = args[0]
                handler = getattr(first, '_eh', None)

            if handler is not None and isinstance(handler, ExceptionHandler):
                return handler.safe_execute(
                    lambda: func(*args, **kwargs),
                    default_return=default_return,
                    operation=operation or func.__name__,
                )
            elif logger is not None:
                # 退化为函数级异常处理
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    tb = traceback.format_exc()[-120:]
                    label = f"[{operation or func.__name__}] " if (operation or func.__name__) else ""
                    logger.debug('%s跳过: %s', label, tb)
                    return default_return
            else:
                return func(*args, **kwargs)

        return wrapper

    return decorator
