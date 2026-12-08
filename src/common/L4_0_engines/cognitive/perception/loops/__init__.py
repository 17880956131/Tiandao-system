# -*- coding: utf-8 -*-
"""感知循环子模块

包含:
  - cognition.py — PerceptionCognitionLoop (感知→认知→Token 全链路闭环)
  - audio.py     — AudioPerceptionLoop / AcousticPerceptionLoop (听觉/声觉循环)
"""
from .audio import AUDIO_PERCEPTION, ACOUSTIC_PERCEPTION

__all__ = [
    "AUDIO_PERCEPTION",
    "ACOUSTIC_PERCEPTION",
]
