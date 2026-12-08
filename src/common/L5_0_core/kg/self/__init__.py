# -*- coding: utf-8 -*-
"""
kg_self — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib
from ..base import KgBase

_MODULE_MAP = {
    'EntityExtractor': '.builder_knowledge',
    'KGStorage': '.builder_storage',
    'KnowledgeFusion': '.builder_knowledge',
    'RelationExtractor': '.builder_knowledge',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
