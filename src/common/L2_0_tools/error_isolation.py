# -*- coding: utf-8 -*-
"""错误隔离装饰器 — 用于隔离组件执行错误，防止单个组件失败影响整个系统"""
import functools
import time
import traceback
from typing import Any, Callable


class ErrorIsolationDecorator:
    """错误隔离装饰器"""

    @staticmethod
    def isolate_errors(func: Callable) -> Callable:
        """隔离函数执行错误，失败时返回 None 并记录错误"""
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                component_name = func.__name__
                error_trace = traceback.format_exc()
                print(f"[ErrorIsolation] 组件 {component_name} 执行失败: {e}")
                print(f"错误详情:\n{error_trace}")
                return None
        return wrapper

    @staticmethod
    def isolate_errors_with_return(default_return: Any = None):
        """隔离函数执行错误并返回默认值"""
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs) -> Any:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    component_name = func.__name__
                    print(f"[ErrorIsolation] 组件 {component_name} 执行失败: {e}")
                    return default_return
            return wrapper
        return decorator

    @staticmethod
    def isolate_errors_with_retry(max_retries: int = 3, retry_delay: float = 1.0):
        """隔离函数执行错误并支持重试"""
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs) -> Any:
                for attempt in range(max_retries):
                    try:
                        return func(*args, **kwargs)
                    except Exception as e:
                        component_name = func.__name__
                        if attempt < max_retries - 1:
                            print(f"[ErrorIsolation] 组件 {component_name} 执行失败 "
                                  f"(尝试 {attempt + 1}/{max_retries}): {e}")
                            print(f"等待 {retry_delay} 秒后重试...")
                            time.sleep(retry_delay)
                        else:
                            print(f"[ErrorIsolation] 组件 {component_name} 执行失败 "
                                  f"(已重试 {max_retries} 次): {e}")
                            return None
            return wrapper
        return decorator


error_isolator = ErrorIsolationDecorator()

__all__ = ["ErrorIsolationDecorator", "error_isolator"]
