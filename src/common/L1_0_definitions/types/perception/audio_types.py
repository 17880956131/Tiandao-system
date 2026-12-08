# -*- coding: utf-8 -*-
"""音频格式类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class AudioFormat(Enum):
    PCM_16BIT = 'pcm_16bit'
    PCM_32BIT = 'pcm_32bit'
    FLOAT32 = 'float32'


__all__ = ["AudioFormat"]
