# -*- coding: utf-8 -*-
"""
hardware — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

_MODULE_MAP = {
    'GPUArchitecture': '.aware_types',
    'HardwareAbstractionLayer': '.abstraction_layer',
    'HardwareKnowledgeGraph': '.aware_core',
    'MemoryTier': '.aware_types',
    'TensorCoreSpec': '.aware_types',
    'WarpSpec': '.aware_types',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
