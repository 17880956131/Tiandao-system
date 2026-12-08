# -*- coding: utf-8 -*-
"""
runtime_validator — 运行时验证子模块

金字塔沉积架构:
  - base.py: 基类 (RuntimeValidatorBase)
  - baseline.py: 黄金基线存储 (GoldenBaselineStore)
  - checkpoint.py: 三层检查点 (ThreeLayerCheckpoint)
  - comparator.py: 输出比较器 (OutputComparator)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import RuntimeValidatorBase

_MODULE_MAP = {
    'RuntimeValidatorBase': '.base',
    'GoldenBaselineStore': '.baseline',
    'OutputComparator': '.comparator',
    'ThreeLayerCheckpoint': '.checkpoint',
    'get_golden_store': '.baseline',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
