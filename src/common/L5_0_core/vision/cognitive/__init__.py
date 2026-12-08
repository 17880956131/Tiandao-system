# -*- coding: utf-8 -*-
"""
visual_cognitive — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib
from ..base import VisionBase

_MODULE_MAP = {
    'AdaptiveCorrectionEngine': '.closed_loop',
    'AlignedSource': '.closed_loop',
    'ClosedLoopResult': '.closed_loop',
    'ClosedLoopVisualLearn': '.closed_loop',
    'CorrectionAction': '.closed_loop',
    'Discrepancy': '.closed_loop',
    'DiscrepancyDetector': '.closed_loop',
    'DiscrepancyType': '.closed_loop',
    'TriSourceAligner': '.closed_loop_perception',
    'VisualToCognitiveBridge': '.bridge_pipeline',
    'closed_loop': '.closed_loop',
    'create_visual_cognitive_bridge': '.bridge_pipeline',
    'demo_apple_scenario': '.closed_loop',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
