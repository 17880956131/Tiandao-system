"""数学后端配置化工厂（P714 数学内核解耦专项）。

本模块替代原先 ``__init__.py`` 里硬编码的 ``if/elif`` 工厂，
改为从 ``configs/model/math_backends.yaml`` 动态加载后端类。

硬约束：
    - 本文件**顶层绝对不能 import torch / numpy**。
    - 后端类的具体 import 必须在函数体内通过 ``importlib.import_module``
      惰性执行——只有调用 ``get_math_backend()`` 时才真正加载 torch/numpy。
    - 配置读取走 ``config_router.load_yaml_config``，不硬编码文件路径。

作者：徐源泽（17880） + AI 辅助
创建日期：2026-10-15
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional

from common.L5_0_core.math.backend_base import MathBackend

# 模块级缓存：配置只加载一次，已实例化的后端实例复用，避免重复构造。
_config_cache: Optional[Dict[str, Any]] = None
_backend_cache: Dict[str, MathBackend] = {}


def _load_config() -> Dict[str, Any]:
    """惰性加载并缓存 math_backends 配置。"""
    global _config_cache
    if _config_cache is None:
        # 在函数体内 import，避免在 math 包顶层引入 config_router 的传递依赖。
        from common.L3_0_base.config.config_router import load_yaml_config
        _config_cache = load_yaml_config("math_backends") or {}
    return _config_cache


def _resolve_class(class_path: str) -> type:
    """把 ``a.b.c.ClassName`` 字符串解析成类对象。

    用 importlib.import_module 动态导入，不在本模块顶层 import torch/numpy。
    """
    if "." not in class_path:
        raise ImportError(
            f"Invalid class_path {class_path!r}: "
            "expected 'package.module.ClassName' format."
        )
    module_path, _, class_name = class_path.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise ImportError(
            f"Failed to import backend module {module_path!r} "
            f"for class_path {class_path!r}: {e}"
        ) from e
    try:
        return getattr(module, class_name)
    except AttributeError as e:
        raise ImportError(
            f"Module {module_path!r} has no attribute {class_name!r} "
            f"(class_path={class_path!r})."
        ) from e


def _get_backend_entry(name: str) -> Dict[str, Any]:
    """按名字取后端配置条目，未找到/未启用抛 ValueError。"""
    cfg = _load_config()
    backends: Dict[str, Any] = cfg.get("backends", {}) or {}
    if name not in backends:
        available = sorted(list_available_backends())
        raise ValueError(
            f"Unknown math backend: {name!r}. "
            f"Available enabled backends: {available}"
        )
    entry = backends[name] or {}
    if not entry.get("enabled", False):
        raise ValueError(
            f"Math backend {name!r} is disabled in config. "
            f"Set enabled: true to use it."
        )
    if "class_path" not in entry:
        raise ValueError(
            f"Math backend {name!r} config missing 'class_path' field."
        )
    return entry


def get_math_backend(name: Optional[str] = None) -> MathBackend:
    """按名字返回一个 MathBackend 实例（带缓存）。

    Args:
        name: 后端名。为 None 时使用配置里的 ``default_backend``。

    Returns:
        MathBackend 实例；同名后端重复调用返回缓存的同一个实例。

    Raises:
        ValueError: 未知后端名、后端被禁用、配置缺 class_path。
        ImportError: class_path 指向的模块或类不存在。
    """
    if name is None:
        cfg = _load_config()
        name = cfg.get("_meta", {}).get("default_backend", "pytorch")
    key = str(name).strip().lower()

    # 缓存命中直接返回。
    if key in _backend_cache:
        return _backend_cache[key]

    entry = _get_backend_entry(key)
    cls = _resolve_class(entry["class_path"])
    kwargs = entry.get("default_kwargs") or {}
    instance = cls(**kwargs)

    if not isinstance(instance, MathBackend):
        raise TypeError(
            f"Backend class {entry['class_path']!r} does not inherit "
            f"MathBackend (got {type(instance)!r})."
        )

    _backend_cache[key] = instance
    return instance


def list_available_backends() -> List[str]:
    """返回所有 enabled=true 的后端名列表（保持配置里的声明顺序）。"""
    cfg = _load_config()
    backends: Dict[str, Any] = cfg.get("backends", {}) or {}
    return [
        name for name, entry in backends.items()
        if (entry or {}).get("enabled", False)
    ]


def reload_config() -> None:
    """强制下次 get_math_backend 时重新加载配置。

    注意：已实例化并缓存的后端实例不会被清除；如需重建实例，
    请同时调用 ``clear_backend_cache()``。
    """
    global _config_cache
    _config_cache = None


def clear_backend_cache() -> None:
    """清空已实例化的后端缓存（下次 get_math_backend 会重新构造）。"""
    _backend_cache.clear()


__all__ = [
    "get_math_backend",
    "list_available_backends",
    "reload_config",
    "clear_backend_cache",
]
