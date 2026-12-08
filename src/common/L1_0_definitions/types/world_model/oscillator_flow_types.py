# -*- coding: utf-8 -*-
"""振子光流引擎 — 类型定义（L1 定义层）

从 L4_0_engines.world.model.oscillator.flow.engine 下沉的纯数据类型，包含：
  - EngineMode: 引擎模式枚举
  - OscillatorFlowConfig: 振子流配置
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EngineMode(Enum):
    IMAGE = "image"
    VIDEO = "video"
    ENCODE = "encode"
    UNIFIED = "unified"


@dataclass
class OscillatorFlowConfig:
    oscillator_coupling: float = 0.5
    oscillator_steps: int = 3
    oscillator_flow_influence: float = 0.3
    diffusion_steps: int = 10
    diffusion_strength: float = 0.7
    diffusion_mode: str = "edge_guided"
    flow_algorithm: str = "farneback"
    flow_interpolate: bool = True
    use_oscillator_attention: bool = True
    keyframe_interval: int = 5
    mode: EngineMode = EngineMode.UNIFIED
