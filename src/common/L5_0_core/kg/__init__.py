# -*- coding: utf-8 -*-
"""
kg — 知识图谱子模块

金字塔沉积架构:
  - base.py: 基类 (KgBase)
  - open/: 开放知识图谱 (KGOpenGenerator, OpenExtractor, ...)
  - self/: 自构建知识图谱 (EntityExtractor, RelationExtractor, ...)
  - ops/: 运行时操作 (KGActiveExplorer, KGLearner, KGLoader, ...)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import KgBase

_MODULE_MAP = {
    'KgBase': '.base',
    'CanonicalRelation': '.open.types',
    'CanonicalizedTriple': '.open.types',
    'ExtractedFragment': '.open.types',
    'FragmentDefiner': '.open.generator',
    'GenerateSession': '.open.types',
    'KGOpenGenerator': '.open.generator',
    'OpenExtractor': '.open.generator',
    'TripleCanonicalizer': '.open.generator',
    '_GLOBAL_DICTIONARY': '.open.data',
    '_RELATION_MAP': '.open.data',
    'EntityExtractor': '.self.builder_knowledge',
    'KGStorage': '.self.builder_storage',
    'KnowledgeFusion': '.self.builder_knowledge',
    'RelationExtractor': '.self.builder_knowledge',
    'KGActiveExplorer': '.ops.active_explorer',
    'KnowledgeDecayScheduler': '.ops.decay_scheduler',
    'KGLearner': '.ops.learner',
    'KGLoader': '.ops.loader',
    'KGOnDemand': '.ops.on_demand',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
