# -*- coding: utf-8 -*-
"""vision — 子模块"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import VisionBase

_MODULE_MAP = {
    'AdaptiveCorrectionEngine': '.cognitive.closed_loop',
    'AlignedSource': '.cognitive.closed_loop',
    'ClosedLoopResult': '.cognitive.closed_loop',
    'ClosedLoopVisualLearn': '.cognitive.closed_loop',
    'CognitiveVisionBridge': '.yolo.chain_pipeline',
    'CorrectionAction': '.cognitive.closed_loop',
    'Discrepancy': '.cognitive.closed_loop',
    'DiscrepancyDetector': '.cognitive.closed_loop',
    'DiscrepancyType': '.cognitive.closed_loop',
    'TriSourceAligner': '.cognitive.closed_loop_perception',
    'VisionBase': '.base',
    'VisualToCognitiveBridge': '.cognitive.bridge_pipeline',
    'YOLODetectorBackend': '.yolo.chain_detector',
    'YOLOVisionChain': '.yolo.chain_pipeline',
    'YOLOVisionRenderer': '.yolo.chain_pipeline',
    'create_closed_loop': '.cognitive.closed_loop',
    'create_visual_cognitive_bridge': '.cognitive.bridge_pipeline',
    'create_yolo_chain': '.yolo.chain_pipeline',
    'demo_apple_scenario': '.cognitive.closed_loop',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

