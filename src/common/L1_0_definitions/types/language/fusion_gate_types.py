# -*- coding: utf-8 -*-
"""多模态融合门 — 类型定义（L1 定义层）

从 L4_0_engines.language.multimodal.fusion.gate 下沉的纯数据类型，包含：
  - ChannelQuality: 通道质量
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChannelQuality:
    name: str
    attention_weight: float = 1.0
    recent_snr: float = 1.0
    is_active: bool = True
    consecutive_failures: int = 0
    last_update: float = 0.0
