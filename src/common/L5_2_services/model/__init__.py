# -*- coding: utf-8 -*-
"""model — 子模块"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import ModelBase

_MODULE_MAP = {
    'AssembledModel': '.architecture.builder_model',
    'ModelBase': '.base',
    'bridge_to_cognitive_impl': '.architecture.builder_features',
    'extract_vision_features_impl': '.architecture.builder_features',
    'resolve_feature_from_module': '.architecture.builder_features',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

