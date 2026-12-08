# -*- coding: utf-8 -*-
"""
dynamic_topology — 动态拓扑子模块

金字塔沉积架构:
  - base.py: 基类 (DynamicTopologyBase)
  - config.py: 配置加载与图构建 (ConfigLoader, DAGBuilder, TopoSorter)
  - feedback.py: 反馈收集与自适应调度 (FeedbackCollector, AdaptiveScheduler, StepSnapshot)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import DynamicTopologyBase

_MODULE_MAP = {
    'DynamicTopologyBase': '.base',
    'ConfigLoader': '.config',
    'DAGBuilder': '.config',
    'TopoSorter': '.config',
    'AdaptiveScheduler': '.feedback',
    'FeedbackCollector': '.feedback',
    'StepSnapshot': '.feedback',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")