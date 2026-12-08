# -*- coding: utf-8 -*-
"""皮层行波 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.wave.cortical.traveling.belt 下沉的纯数据类型，包含：
  - TravelingWaveState: 行波状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class TravelingWaveState:
    forward_theta: Optional[Any] = None
    backward_beta: Optional[Any] = None
    delta_sync: Optional[Any] = None
    alpha_idle: Optional[Any] = None
    gamma_binding: Optional[Any] = None
    wave_power: Dict[str, float] = field(default_factory=dict)
    cross_frequency_coupling: float = 0.0
    reaction_time_pred_ms: float = 0.0
    memory_update_strength: float = 0.0
    consciousness_coherence: float = 0.0
    sleep_depth: float = 0.0
    default_mode_activity: float = 0.0
    timestamp: float = 0.0
