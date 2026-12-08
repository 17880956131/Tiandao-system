# -*- coding: utf-8 -*-
"""外部后端注册表 + 配置驱动工厂。

复用项目既有装配模式（module_registry 类槽 + importlib 点分路径解析）：
配置声明 ``kind``（注册槽）或显式 ``class_path``，工厂解析目标类、用
``settings`` 构造实例，再包进通用 :class:`DelegatingExternalBackend`。

本模块只做装配与可用性决策，不实现任何后端算法；变体差异全部来自组合配置。
"""
from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Type

from common.L3_0_base.base.external_backend.adapter import DelegatingExternalBackend
from common.L3_0_base.base.external_backend.protocol import (
    ExternalBackend,
    ExternalBackendConfig,
    ExternalBackendUnavailableError,
)

logger = logging.getLogger(__name__)


@dataclass
class _TargetEntry:
    """注册表内一个后端槽位的元信息。"""
    class_path: str
    capabilities: Dict[str, Any] = field(default_factory=dict)
    availability_attr: str = "_available"
    #: 降级槽位：在接缝层强制标注不可用，并带具体降级原因。
    degraded: bool = False
    degraded_reason: str = ""


# kind -> 槽位元信息
_TARGET_REGISTRY: Dict[str, _TargetEntry] = {}


def register_target(kind: str, class_path: str,
                    capabilities: Optional[Dict[str, Any]] = None,
                    availability_attr: str = "_available",
                    degraded: bool = False,
                    degraded_reason: str = "") -> None:
    """注册一个后端槽位（kind → 目标类路径 + 能力/可用性元信息）。

    注册只记录元信息，不触发目标类导入；实例化延迟到工厂装配时。

    Args:
        degraded: True 表示该槽位是确定性降级兜底，装配时在接缝层强制
            标注不可用（``available_override=False``），不改动目标类自身
            的可用性语义。
        degraded_reason: 降级原因，透传到适配层 ``degraded_reason()``。
    """
    _TARGET_REGISTRY[kind] = _TargetEntry(
        class_path=class_path,
        capabilities=dict(capabilities or {}),
        availability_attr=availability_attr,
        degraded=degraded,
        degraded_reason=degraded_reason,
    )


def _import_class(class_path: str) -> Type[Any]:
    """按 ``pkg.mod.Class`` 点分路径导入并返回类对象。"""
    if "." not in class_path:
        raise ValueError(f"非法 class_path（需 pkg.mod.Class）: {class_path!r}")
    module_name, _, class_name = class_path.rpartition(".")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def build_external_backend(config: Dict[str, Any] | ExternalBackendConfig,
                           ) -> Optional[ExternalBackend]:
    """按组合配置装配一个外部后端适配实例。

    Args:
        config: :class:`ExternalBackendConfig` 或等价字典。

    Returns:
        - ``enabled=False`` → None；
        - 装配成功 → :class:`DelegatingExternalBackend`（即使后端降级也返回，
          由状态报告 degraded）；
        - 不可用且 ``fallback=unavailable`` → 抛
          :class:`ExternalBackendUnavailableError`。

    Raises:
        ExternalBackendUnavailableError: 类路径解析失败 / 目标不可用且配置
            要求不可用即报错。
        ValueError: 配置缺少 kind 且未给 class_path。
    """
    cfg = config if isinstance(config, ExternalBackendConfig) else ExternalBackendConfig(**config)

    if not cfg.enabled:
        logger.info("[external_backend] 槽位 %s 已禁用，跳过装配", cfg.kind)
        return None

    entry = _TARGET_REGISTRY.get(cfg.kind)
    class_path = cfg.class_path or (entry.class_path if entry else None)
    if not class_path:
        raise ValueError(
            f"外部后端 {cfg.kind!r} 既未注册槽位也未提供 class_path")

    try:
        target_cls = _import_class(class_path)
    except Exception as e:  # noqa: BLE001 — 导入失败纳入降级/报错语义
        logger.warning("[external_backend] 解析 %s 失败: %s", class_path, e)
        if cfg.fallback == "unavailable":
            raise ExternalBackendUnavailableError(
                f"后端 {cfg.kind} 类路径不可解析: {e}") from e
        # degraded：返回 None 由调用方按缺失处理；不构造空壳伪装可用。
        return None

    try:
        target = target_cls(**dict(cfg.settings))
    except Exception as e:  # noqa: BLE001
        logger.warning("[external_backend] 实例化 %s 失败: %s", class_path, e)
        if cfg.fallback == "unavailable":
            raise ExternalBackendUnavailableError(
                f"后端 {cfg.kind} 实例化失败: {e}") from e
        return None

    capabilities = dict(cfg.capabilities)
    avail_attr = "_available"
    available_override: Optional[bool] = None
    degraded_reason = ""
    if entry is not None:
        capabilities.update({k: v for k, v in entry.capabilities.items()
                             if k not in capabilities})
        avail_attr = entry.availability_attr
        if entry.degraded:
            # 降级槽位在接缝层强制不可用；目标类自身可用性语义保持不变。
            available_override = False
            degraded_reason = entry.degraded_reason

    adapter = DelegatingExternalBackend(
        target=target,
        kind=cfg.kind,
        capabilities=capabilities,
        availability_attr=avail_attr,
        unavailable_reason=degraded_reason,
        available_override=available_override,
        config=dict(cfg.settings),
    )
    adapter.initialize()

    if not adapter.is_available():
        reason = adapter.degraded_reason() or "外部依赖未就绪"
        logger.info("[external_backend] %s 降级: %s", cfg.kind, reason)
        if cfg.fallback == "unavailable":
            adapter.shutdown()
            raise ExternalBackendUnavailableError(
                f"后端 {cfg.kind} 不可用: {reason}")

    return adapter


def registered_kinds() -> list:
    """返回当前已注册槽位 id 列表（测试/审计用）。"""
    return sorted(_TARGET_REGISTRY.keys())
