# -*- coding: utf-8 -*-
"""标注引擎 — 核心存储与流水线

沉积自 L5_0_core 顶层的 2 个 annotation_engine_*.py 文件
"""
from __future__ import annotations

__all__ = ["core", "pipeline", "verified_reader"]


def __getattr__(name):
    import importlib
    if name in __all__:
        return importlib.import_module(f".{name}", __package__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
