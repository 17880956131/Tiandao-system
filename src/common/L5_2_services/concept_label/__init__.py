# -*- coding: utf-8 -*-
"""
concept_label — 概念标签桥接子模块

金字塔沉积架构:
  - base.py: 基类 (ConceptLabelBase)
  - bridge_registry.py: 多语种概念标签注册表 (ConceptLabelRegistry)
  - bridge_learner.py: 中文标签交互学习器 (ChineseLabelLearner)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import ConceptLabelBase

_MODULE_MAP = {
    'ConceptLabelBase': '.base',
    'ChineseLabelLearner': '.bridge_learner',
    # [架构修复 2026-08-30] 原映射到不存在的 .types/.bridge_registry 模块，
    # 改为正确的绝对导入路径。ConceptLabels 已下沉到 L1。
    'ConceptLabelRegistry': 'common.L4_0_engines.cognitive.integrations.bridges.concept.label',
    'ConceptLabels': 'common.L1_0_definitions.types.concept',
    'LearningEpisode': 'common.L1_0_definitions.types.programming_types',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")