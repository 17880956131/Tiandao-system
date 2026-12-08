# -*- coding: utf-8 -*-
"""跨模态流 — 类型定义（L1 定义层）

从 L4_1_models.neuro.cross.modal.flow 下沉的纯数据类型，包含：
  - XFMConfig: 跨模态流配置
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class XFMConfig:
    latent_dim: int = 256
    time_embed_dim: int = 128
    hidden_dims: Tuple[int, ...] = (512, 512, 256)
    dropout: float = 0.1
    solver: str = "euler"
    default_steps: int = 50
    min_steps: int = 10
    max_steps: int = 200
    velocity_clip: float = 10.0
