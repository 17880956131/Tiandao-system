# -*- coding: utf-8 -*-
"""
工具基类模块

包含：抽象工具基类 BaseTool
"""
import time
import threading
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from collections import defaultdict

from .tool_types import (
    ToolStatus,
    ToolMetadata,
    ToolExecution,
    ToolStats,
)


class ToolBase:
    """工具基类（旧别名，保留向后兼容）"""
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        self.name = name or self.__class__.__name__
        self.config = config or {}
        self.logger = logging.getLogger(self.name)


# DEPRECATED: Use common.L3_0_base.base.tool.tool_registry.BaseTool instead
class BaseTool(ABC):
    """
    .. deprecated::
        请使用 :class:`foundation.L3_0_base.tool_registry.BaseTool` 代替。
        此版本将在未来版本中移除。

    工具基类
    所有工具的抽象基类
    """

    def __init__(self, metadata: ToolMetadata):
        self.metadata = metadata
        self._status = ToolStatus.AVAILABLE
        self._current_execution: Optional[ToolExecution] = None
        self._stats: Dict[str, int] = defaultdict(int)
        self._execution_history: List[ToolExecution] = []
        self._lock = threading.Lock()

    def execute(self, **kwargs) -> Any:
        """执行工具"""
        start_time = time.time()

        execution = ToolExecution(
            execution_id=f"exec_{int(start_time * 1000)}",
            tool_name=self.metadata.name,
            arguments=kwargs,
            start_time=start_time
        )

        self._current_execution = execution

        try:
            self._validate_params(kwargs)
            self._status = ToolStatus.BUSY

            result = self._execute_impl(**kwargs)

            execution.success = True
            execution.result = result
            execution.end_time = time.time()
            execution.execution_time_ms = (
                execution.end_time - execution.start_time) * 1000

            self._stats['total'] += 1
            self._stats['success'] += 1

            self._record_execution(execution)

            return result

        except Exception as e:
            execution.success = False
            execution.error = str(e)
            execution.end_time = time.time()
            execution.execution_time_ms = (
                execution.end_time - execution.start_time) * 1000

            self._stats['total'] += 1
            self._stats['failed'] += 1

            self._record_execution(execution)

            raise

        finally:
            self._status = ToolStatus.AVAILABLE
            self._current_execution = None

    @abstractmethod
    def _execute_impl(self, **kwargs) -> Any:
        """实际执行逻辑 - 子类必须实现"""

    def _validate_params(self, params: Dict[str, Any]):
        """验证参数"""
        for param_def in self.metadata.parameters:
            value = params.get(param_def.name, param_def.default)
            valid, error = param_def.validate(value)
            if not valid:
                raise ValueError(error)

    def _record_execution(self, execution: ToolExecution):
        """记录执行"""
        with self._lock:
            self._execution_history.append(execution)
            if len(self._execution_history) > 100:
                self._execution_history.pop(0)

    def get_status(self) -> ToolStatus:
        """获取状态"""
        return self._status

    def get_stats(self) -> ToolStats:
        """获取统计"""
        with self._lock:
            total = self._stats['total']
            success = self._stats['success']
            failed = self._stats['failed']

            execution_times = [
                e.execution_time_ms for e in self._execution_history]
            avg_time = sum(execution_times) / \
                len(execution_times) if execution_times else 0

            last_used = max(
                (e.start_time for e in self._execution_history), default=0)

            error_types = defaultdict(int)
            for e in self._execution_history:
                if not e.success and e.error:
                    error_types[type(e.error).__name__] += 1

            return ToolStats(
                total_calls=total,
                successful_calls=success,
                failed_calls=failed,
                avg_execution_time_ms=avg_time,
                success_rate=success / total if total > 0 else 0,
                last_used=last_used,
                error_count_by_type=dict(error_types)
            )

    def get_recent_executions(self, limit: int = 10) -> List[ToolExecution]:
        """获取最近执行"""
        with self._lock:
            return self._execution_history[-limit:]
