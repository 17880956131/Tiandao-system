# -*- coding: utf-8 -*-
"""TTS 情感调制 — 类型定义（L1 定义层）

从 L4_1_models.tts.emotion_modulator 下沉的纯数据类型，包含：
  - Emotion: 情感枚举
"""
from __future__ import annotations

from enum import Enum


class Emotion(Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    SURPRISED = "surprised"
    CURIOUS = "curious"
    FATIGUED = "fatigued"
