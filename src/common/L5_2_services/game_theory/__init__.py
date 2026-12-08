# -*- coding: utf-8 -*-
"""
game_theory — 博弈论子模块

金字塔沉积架构:
  - base.py: 基类 (GameTheoryBase)
  - core.py: 核心求解器 (GameTheoryIntegrator)
  - strategies.py: 博弈策略
  - types.py: 数据类型
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import GameTheoryBase

_MODULE_MAP = {
    'GameTheoryBase': '.base',
    'GameModel': '.types',
    'GameTheoryIntegrator': '.core',
    'always_cooperate': '.strategies',
    'always_defect': '.strategies',
    'tit_for_tat': '.strategies',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
