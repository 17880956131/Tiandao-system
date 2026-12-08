# -*- coding: utf-8 -*-
"""插件系统服务

PluginManager + PluginContext/AlgorithmPlugin 基类（来自 L3）
"""
from __future__ import annotations

__all__ = ["core", "manager_core"]


def __getattr__(name):
    import importlib
    if name in __all__:
        return importlib.import_module(f".{name}", __package__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
