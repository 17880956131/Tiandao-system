# -*- coding: utf-8 -*-
"""
self_optimizing — 自优化子模块

金字塔沉积架构:
  - base.py: 基类 (SelfOptimizingBase)
  - hal_db.py: 硬件经验数据库 (HardwareExperienceDB)
  - hal_optimizer.py: HAL 优化器 (HALTuner, GAGeneration)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import SelfOptimizingBase

_MODULE_MAP = {
    'SelfOptimizingBase': '.base',
    'GAGeneration': '.hal_optimizer',
    'HALTuner': '.hal_optimizer',
    'HardwareExperienceDB': '.hal_db',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
