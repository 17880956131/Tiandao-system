# -*- coding: utf-8 -*-
"""全局预处理单元 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.processing.global_preprocessor 下沉的纯数据类型，包含：
  - LanguagePreprocessResult: 语言预处理结果
  - VisualPreprocessResult: 视觉预处理结果
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class LanguagePreprocessResult:
    cleaned_text: str
    tokens: List[str]
    normalized_text: str
    intent: str
    entities: List[str]
    confidence: float


@dataclass
class VisualPreprocessResult:
    resized_image: Any
    normalized_image: Any
    grayscale_image: Any
    edge_image: Any
    feature_map: Optional[Any]
    resolution: tuple
