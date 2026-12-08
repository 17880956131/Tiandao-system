# -*- coding: utf-8 -*-
"""通用委托适配层 — DelegatingExternalBackend。

本类是 #71 唯一的通用适配壳：包装一个既有的外部后端实例，把统一生命周期、
可用性与状态语义映射到目标对象已有方法。**不重写后端算法**，目标对象的
行为、导入路径、权重/状态原样保留；后续迁移其他后端时复用本壳，按配置
声明可用性属性 / 能力描述即可，不为每个变体新建适配类。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from common.L3_0_base.base.external_backend.protocol import ExternalBackend


class DelegatingExternalBackend(ExternalBackend):
    """将既有后端实例委托包装为 :class:`ExternalBackend`。

    Args:
        target: 既有后端实例（保持其原有类型与行为，不在此改写）。
        kind: 后端槽位 id，覆盖默认 ``delegating``。
        capabilities: 能力描述字典，缺省空。
        availability_attr: 目标对象上表征可用性的属性名或零参方法名；
            缺省 ``_available``；找不到该属性时默认视为可用。
        unavailable_reason: 不可用原因说明，可被子类/配置覆盖。
        available_override: 可用性强制覆盖；非 None 时跳过目标属性探测，
            直接采用该布尔值（用于降级槽位在接缝层标注不可用，而不改动目标
            类自身的可用性语义）。
        config: 原始组合配置（透传给 BaseModule.config）。
    """

    def __init__(self, target: Any, kind: Optional[str] = None,
                 capabilities: Optional[Dict[str, Any]] = None,
                 availability_attr: str = "_available",
                 unavailable_reason: str = "",
                 available_override: Optional[bool] = None,
                 config: Optional[Dict[str, Any]] = None):
        self._target = target
        self._availability_attr = availability_attr
        self._capabilities = dict(capabilities or {})
        self._unavailable_reason = unavailable_reason
        self._available_override = available_override
        resolved_kind = kind or self.BACKEND_KIND
        super().__init__(resolved_kind, config)
        self.BACKEND_KIND = resolved_kind

    @property
    def target(self) -> Any:
        """被包装的既有后端实例（保留其原始类型/状态，供必要时直连）。"""
        return self._target

    # ── ExternalBackend 契约 ──────────────────────────────────────────

    def is_available(self) -> bool:
        if self._available_override is not None:
            return bool(self._available_override)
        attr = self._availability_attr
        if attr and hasattr(self._target, attr):
            value: Any = getattr(self._target, attr)
            if callable(value):
                try:
                    value = value()
                except Exception:  # noqa: BLE001 — 探测异常视为不可用，不抛出
                    return False
            return bool(value)
        # 目标未暴露可用性属性：默认视为可用（适配层应在能力描述中注明）。
        return True

    def get_capabilities(self) -> Dict[str, Any]:
        return dict(self._capabilities)

    def degraded_reason(self) -> str:
        return self._unavailable_reason

    # ── 生命周期委托（目标有同名方法才委托，否则走 BaseModule 默认空实现）──

    def _initialize(self) -> None:
        initializer = getattr(self._target, "initialize", None)
        if callable(initializer):
            initializer()

    def _shutdown(self) -> None:
        closer = getattr(self._target, "shutdown", None)
        if callable(closer):
            closer()

    # ── 通用领域调用委托（领域操作由适配壳按目标方法名透传）────────────

    def invoke(self, method: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        """按方法名（或属性名）访问目标后端。

        - 目标属性为可调用方法：payload 为 dict 时按关键字传参，否则位置传参；
        - 目标属性为非可调用（property / 字段）：直接返回该属性值，忽略 payload。
        """
        if not hasattr(self._target, method):
            raise AttributeError(
                f"后端 {self.BACKEND_KIND} 无方法 {method!r}")
        value: Any = getattr(self._target, method)
        if not callable(value):
            return value
        fn: Callable[..., Any] = value
        if payload is None:
            return fn()
        if isinstance(payload, dict):
            return fn(**payload)
        return fn(payload)
