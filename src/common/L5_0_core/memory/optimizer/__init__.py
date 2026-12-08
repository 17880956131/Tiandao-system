# -*- coding: utf-8 -*-
"""
memory_optimizer — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib
from ..base import MemoryBase

_MODULE_MAP = {
    'MemoryFileInfo': '.types',
    'MemoryOptimizer': '.core',
    'OptimizationReport': '.types',
    'get_memory_optimizer': '.other',
    'optimize_if_needed': '.other',
    'optimize_now': '.other',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
