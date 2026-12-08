# -*- coding: utf-8 -*-
"""神经 VAE — 类型定义（L1 定义层）

从 L4_1_models.neuro.vae 下沉的纯数据类型，包含：
  - NeuroVAEConfig: 神经 VAE 配置
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NeuroVAEConfig:
    voxel_dim: int = 32768
    hidden_dim: int = 2048
    latent_dim: int = 256
    transformer_depth: int = 4
    transformer_heads: int = 8
    transformer_dropout: float = 0.1
    visual_dim: int = 512
    kl_beta: float = 0.001
    visual_gamma: float = 0.5
    use_visual_alignment: bool = True
