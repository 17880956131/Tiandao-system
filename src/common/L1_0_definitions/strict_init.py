# -*- coding: utf-8 -*-
"""严格启动与统一降级登记（L1 层：纯标准库、无重依赖）。

背景
----
历史上各引擎在初始化时大量使用 ``try/except Exception`` 后静默回退，
导致真正的编程错误（坏导入、错误类名、错误签名）被伪装成"可选组件不可用"，
问题长期不可见。本模块提供唯一的初始化错误处理入口：

1. 每次降级都集中登记（组件、异常类型、消息、完整堆栈、时间），
   供健康检查/端点统一汇总，杜绝"默默吞掉"。
2. 编程/契约错误（ImportError/NameError/AttributeError/TypeError 等）
   属于代码 bug，重试不会变好，默认直接原样抛出。
3. 环境类故障（驱动缺失、设备未连接、超时、文件缺失）默认允许降级，
   但必须留痕；当环境变量 ``TIANDAO_STRICT_INIT`` 为真时，
   连环境故障也直接抛出（fail-fast），用于 CI/排障。

用法
----
    from common.L1_0_definitions.strict_init import handle_init_error

    try:
        self._backend = load_backend()
    except Exception as exc:
        # strict 或编程错误 -> 抛出；否则登记并返回 False，由调用方降级
        handle_init_error("openvino_engine", exc)
        self._backend = None
        return False

查询
    from common.L1_0_definitions.strict_init import degradation_registry
    degradation_registry.snapshot()
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.brand import get_env_var, get_logger

# 编程/契约错误：代码 bug，不会因重试或环境变化而恢复，默认必须暴露。
PROGRAMMING_ERRORS = (
    ImportError,
    NameError,
    AttributeError,
    TypeError,
    SyntaxError,
    ValueError,
)

# 视为"真"的环境变量取值（小写比较）。
_TRUTHY = {"1", "true", "yes", "on"}

_logger = get_logger("strict_init")


def is_strict_init() -> bool:
    """读取 TIANDAO_STRICT_INIT，返回是否启用严格（fail-fast）启动。"""
    raw = get_env_var("STRICT_INIT")
    if raw is None:
        return False
    return str(raw).strip().lower() in _TRUTHY


def is_programming_error(exc: BaseException) -> bool:
    """判断异常是否属于编程/契约错误（而非可预期的环境故障）。"""
    return isinstance(exc, PROGRAMMING_ERRORS)


@dataclass
class DegradationEntry:
    """一次降级事件的完整记录。"""

    component: str
    error_type: str
    message: str
    timestamp: float = field(default_factory=time.time)
    programming_error: bool = False
    traceback_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "component": self.component,
            "error_type": self.error_type,
            "message": self.message,
            "timestamp": self.timestamp,
            "programming_error": self.programming_error,
            "traceback": self.traceback_text,
        }


class DegradationRegistry:
    """进程级统一降级登记器（线程安全单例）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: List[DegradationEntry] = []

    def record(
        self,
        component: str,
        exc: BaseException,
        tb_text: Optional[str] = None,
    ) -> DegradationEntry:
        """登记一次降级，保留完整堆栈。"""
        if tb_text is None:
            tb_text = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )
        entry = DegradationEntry(
            component=str(component),
            error_type=type(exc).__name__,
            message=str(exc) or repr(exc),
            programming_error=is_programming_error(exc),
            traceback_text=tb_text,
        )
        with self._lock:
            self._entries.append(entry)
        return entry

    def snapshot(self) -> List[Dict[str, Any]]:
        """返回全部降级记录的快照。"""
        with self._lock:
            return [e.to_dict() for e in self._entries]

    def summary(self) -> Dict[str, Any]:
        """返回降级汇总（总数、编程错误数、按组件计数）。"""
        with self._lock:
            by_component: Dict[str, int] = {}
            programming = 0
            for e in self._entries:
                by_component[e.component] = by_component.get(e.component, 0) + 1
                if e.programming_error:
                    programming += 1
            return {
                "total": len(self._entries),
                "programming_errors": programming,
                "strict_init": is_strict_init(),
                "by_component": by_component,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


# 进程级单例。
degradation_registry = DegradationRegistry()


def handle_init_error(
    component: str,
    exc: BaseException,
    logger: Optional[logging.Logger] = None,
) -> None:
    """初始化错误的统一处理入口。

    始终先登记（含完整堆栈），随后：

    * 严格模式（TIANDAO_STRICT_INIT=1）：原样重新抛出，启动失败；
    * 编程/契约错误：即使非严格模式也原样抛出（代码 bug 必须修）；
    * 其余环境故障：记录错误日志后返回，由调用方降级。

    Args:
        component: 发生错误的组件标识（如 "openvino_engine"）。
        exc: 捕获到的异常。
        logger: 可选的自定义日志器；默认使用 strict_init 日志器。
    """
    log = logger if logger is not None else _logger
    entry = degradation_registry.record(component, exc)

    strict = is_strict_init()
    if strict:
        log.error(
            "[%s] 严格启动模式下初始化失败，直接抛出: %s: %s",
            component,
            entry.error_type,
            entry.message,
        )
        raise exc

    if entry.programming_error:
        log.error(
            "[%s] 捕获到编程/契约错误（%s），不予静默，直接抛出: %s\n%s",
            component,
            entry.error_type,
            entry.message,
            entry.traceback_text,
        )
        raise exc

    # 环境类故障：允许降级，但必须带完整堆栈显式留痕。
    log.error(
        "[%s] 可选组件初始化失败，已降级: %s: %s\n%s",
        component,
        entry.error_type,
        entry.message,
        entry.traceback_text,
    )
