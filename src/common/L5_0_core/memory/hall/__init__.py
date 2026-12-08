# -*- coding: utf-8 -*-
"""
memory_hall — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib
from ..base import MemoryBase

_MODULE_MAP = {
    'AAAKCompressor': '.layer_compressor',
    'Closet': '.layer',
    'FourLayerMemoryConfig': '.layer',
    'HALL_TYPE_COLORS': '.layer',
    'HALL_TYPE_PRIORITY': '.layer',
    'Hall': '.layer',
    'HallType': '.layer',
    'MemoryHallLayer': '.layer',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
