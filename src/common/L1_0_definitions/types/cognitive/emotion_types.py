# -*- coding: utf-8 -*-
"""情感概念 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.emotion.preset.vs.emergence 下沉的纯数据类型，包含：
  - EmotionConcept: 情感概念预设
  - EmotionComparisonResult: 情感对比结果
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass
class EmotionConcept:
    name: str
    preset_energy: float
    preset_frequency: Tuple[int, int]
    preset_entropy: float
    preset_amplitude: float
    preset_frequency_band: Tuple[float, float]
    preset_description: str
    preset_emotional_tone: str
    preset_activation_pattern: Dict[str, float]
    tolerance: float = 0.2


@dataclass
class EmotionComparisonResult:
    emotion_name: str
    preset: EmotionConcept
    emerged: Dict[str, Any]
    energy_diff: float
    entropy_diff: float
    amplitude_diff: float
    frequency_band_diff: Tuple[float, float]
    activation_diff: Dict[str, float]
    overall_similarity: float
    is_matched: bool
    emerged_description: str
    emerged_tone: str
    timestamp: float
    datetime_str: str
