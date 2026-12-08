# -*- coding: utf-8 -*-
"""
yolo_vision — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib
from ..base import VisionBase

_MODULE_MAP = {
    'CognitiveVisionBridge': '.chain_pipeline',
    'YOLODetectorBackend': '.chain_detector',
    'YOLOVisionChain': '.chain_pipeline',
    'YOLOVisionRenderer': '.chain_pipeline',
    'create_yolo_chain': '.chain_pipeline',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
