# -*- coding: utf-8 -*-
"""memory — 子模块"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import MemoryBase

_MODULE_MAP = {
    'AAAKCompressor': '.hall.layer_compressor',
    'CleanReport': '.ops.cleaner',
    'Closet': '.hall.layer',
    'FourLayerMemoryConfig': '.hall.layer',
    'HALL_TYPE_COLORS': '.hall.layer',
    'HALL_TYPE_PRIORITY': '.hall.layer',
    'Hall': '.hall.layer',
    'HallType': '.hall.layer',
    'MemoryBase': '.base',
    'MemoryCleaner': '.ops.cleaner',
    'MemoryFileInfo': '.optimizer.types',
    'MemoryHallLayer': '.hall.layer',
    'MemoryOptimizer': '.optimizer.core',
    'MemoryPreloadReport': '.ops.preloader',
    'MemoryPreloader': '.ops.preloader',
    'MemoryRecord': '.ops.refinery',
    'MemoryRefinery': '.ops.refinery',
    'OptimizationReport': '.optimizer.types',
    'RefineryReport': '.ops.refinery',
    'get_memory_optimizer': '.optimizer.other',
    'optimize_if_needed': '.optimizer.other',
    'optimize_now': '.optimizer.other',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

