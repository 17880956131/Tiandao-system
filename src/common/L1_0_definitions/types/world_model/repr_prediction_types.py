# -*- coding: utf-8 -*-
"""表征预测世界模型 — 类型定义（L1 定义层）

从 L4_1_models.world_model.models.repr.world.model 下沉的纯数据类型，包含：
  - ReprPrediction: 表征预测输出
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class ReprPrediction:
    next_latent: Any = None
    uncertainty: float = 0.0
    per_head_predictions: Dict[str, Any] = field(default_factory=dict)
    fusion_weights: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.85
    energy_delta: float = 0.0
    attention_shift: float = 0.0
