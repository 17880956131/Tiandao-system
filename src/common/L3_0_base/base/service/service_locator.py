# -*- coding: utf-8 -*-
"""
服务定位器 — 下沉到 foundation 层，解决 engines→runtime 反向依赖

engines 层不直接导入 runtime 层的编排器/管理器，
而是通过 foundation 层的 ServiceLocator 获取服务实例。
runtime 层启动时注册具体实现（服务提供者）。

用法:
  # 获取系统实例
  from common.L3_0_base.base.service.service_locator import get_system
  system = get_system()

  # 获取命名服务
  from common.L3_0_base.base.service.service_locator import get_service
  planner = get_service("action_planner")

  # 注册服务（由 runtime 层调用）
  from common.L3_0_base.base.service.service_locator import register_service
  register_service("action_planner", lambda: ActionPlanner())
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from ..registry.central_registry import central_registry

_system_provider: Optional[Callable[[], Any]] = None
_services: Dict[str, Callable[[], Any]] = {}
# [P607 依赖分层] 已激活实例缓存：二次 get_service 返回同一实例（单例语义），
# 避免每次调用都跑工厂重复构造。工厂失败不缓存（下次 get_service 自然重试）。
_service_instances: Dict[str, Any] = {}


def set_system_provider(provider: Callable[[], Any]) -> None:
    """注册系统实例提供者（由 runtime 层在启动时调用）"""
    global _system_provider
    _system_provider = provider


def get_system() -> Optional[Any]:
    """获取系统实例

    Returns:
        系统实例，如果未注册则返回 None
    """
    if _system_provider is None:
        return None
    try:
        return _system_provider()
    except Exception:
        return None


def register_service(name: str, provider: Callable[[], Any]) -> None:
    """注册命名服务提供者（由 runtime 层在启动时调用）

    Args:
        name: 服务名称
        provider: 服务实例提供者函数（懒加载）
    """
    _services[name] = provider
    # [P607] 重新注册时清掉旧缓存，使新工厂生效
    _service_instances.pop(name, None)
    central_registry.register_service(name, provider)


def get_service(name: str) -> Optional[Any]:
    """获取命名服务实例（[P607] 首次调用跑工厂并缓存；后续返回同一实例）

    Args:
        name: 服务名称

    Returns:
        服务实例，如果未注册或工厂失败则返回 None
    """
    # [P607] 命中缓存直接返回（二次 get_service = 同一实例）
    if name in _service_instances:
        return _service_instances[name]
    provider = _services.get(name)
    if provider is not None:
        try:
            inst = provider()
        except Exception:  # noqa: BLE001 — 工厂失败降级返回 None，不缓存
            return None
        if inst is not None:
            _service_instances[name] = inst
        return inst

    return central_registry.get_service(name)


def has_service(name: str) -> bool:
    """检查命名服务是否已注册"""
    return name in _services


def is_available() -> bool:
    """检查系统实例是否可用"""
    return _system_provider is not None and get_system() is not None


def list_services() -> list:
    """列出所有已注册的服务名称"""
    return sorted(_services.keys())


__all__ = [
    "set_system_provider",
    "get_system",
    "register_service",
    "get_service",
    "has_service",
    "is_available",
    "list_services",
]
