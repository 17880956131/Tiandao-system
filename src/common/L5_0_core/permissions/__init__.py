# -*- coding: utf-8 -*-
"""权限系统 — 用户身份、组织架构、物理密钥、权限等级

沉积自 L5_0_core 顶层的 5 个 permission_*.py 文件
"""
from __future__ import annotations

__all__ = [
    "levels",
    "organization",
    "physical_key",
    "user",
]


def __getattr__(name):
    import importlib
    if name in __all__:
        return importlib.import_module(f".{name}", __package__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
