# -*- coding: utf-8 -*-
"""
physical_key_security — 物理密钥安全子模块

金字塔沉积架构:
  - base.py: 基类 (PhysicalKeySecurityBase)
  - crypto.py: 认证 (PhysicalKeyAuth)
  - engine.py: 异步并行引擎 (AsyncParallelEngine)
  - maintenance.py: 自维护系统 (SelfMaintenanceSystem)
  - platform.py: 商业认知平台 (CommercialCognitivePlatform)
  - storage.py: 隔离存储 (IsolatedServiceMatrix)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import PhysicalKeySecurityBase

_MODULE_MAP = {
    'PhysicalKeySecurityBase': '.base',
    'PhysicalKeyAuth': '.crypto',
    'AsyncParallelEngine': '.engine',
    'SelfMaintenanceSystem': '.maintenance',
    'CommercialCognitivePlatform': '.platform',
    'CostEstimator': '.platform',
    'IsolatedServiceMatrix': '.storage',
    'CognitiveInstance': '.storage',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
