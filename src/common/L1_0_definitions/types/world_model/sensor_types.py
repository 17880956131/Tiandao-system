# -*- coding: utf-8 -*-
"""环境传感器 — 类型定义（L1 定义层）

从 L4_0_engines.world.environment.sensor 下沉的纯数据类型，包含：
  - VisualFeature: 视觉特征
  - AudioFeature: 音频特征
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class VisualFeature:
    brightness: float
    color_saturation: float
    edge_density: float
    motion_diff: float
    frame_mean: Any


@dataclass
class AudioFeature:
    rms: float
    spectral_centroid: float
    energy_change: float
    pulse_rate: float
