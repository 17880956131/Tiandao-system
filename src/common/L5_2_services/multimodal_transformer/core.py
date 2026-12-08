# -*- coding: utf-8 -*-
"""
多模态变换器核心 — 薄壳

正本: common/L4_0_engines/language/multimodal/transformer.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 98.1% 重复 L4 版本，改为重导出
"""
from __future__ import annotations

from common.L4_0_engines.language.multimodal.transformer import (
    MultiModalWorldModel,
    UnifiedConsciousnessInjection,
    FullMultimodalPipeline,
    MultiModalDataGenerator,
    AudioTransformerEncoder,
    VisualCNNTransformer,
    LanguageProjector,
)

__all__ = [
    "MultiModalWorldModel",
    "UnifiedConsciousnessInjection",
    "FullMultimodalPipeline",
    "MultiModalDataGenerator",
    "AudioTransformerEncoder",
    "VisualCNNTransformer",
    "LanguageProjector",
]
