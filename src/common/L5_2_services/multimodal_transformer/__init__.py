# -*- coding: utf-8 -*-
"""
multimodal_transformer — 多模态 Transformer 子模块

金字塔沉积架构:
  - base.py: 基类 (MultimodalTransformerBase)
  - core.py: 核心模型 (MultiModalWorldModel, FullMultimodalPipeline)
  - encoder.py: 编码器 (AudioTransformerEncoder, VisualCNNTransformer)
  - types.py: 数据类型
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import MultimodalTransformerBase

_MODULE_MAP = {
    'MultimodalTransformerBase': '.base',
    'AudioTransformerEncoder': '.encoder',
    'EncoderOutput': '.types',
    'FullMultimodalPipeline': '.core',
    'LanguageProjector': '.encoder',
    'MultiModalDataGenerator': '.core',
    'MultiModalWorldModel': '.core',
    'MultimodalConfig': '.types',
    'MultimodalInput': '.types',
    'MultimodalOutput': '.types',
    'UnifiedConsciousnessInjection': '.core',
    'VisualCNNTransformer': '.encoder',
    'WorldModelOutput': '.types',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
