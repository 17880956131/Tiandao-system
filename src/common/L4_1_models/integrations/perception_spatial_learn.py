# -*- coding: utf-8 -*-
"""P924 可学解码器 + 跨模态对齐层（registered/disabled，零启用）。

承接 P923 固定投影 stub 的未达项：
- LearnableDecoder: 256D 统一表征 -> 视觉特征(128)/音频线索(2) 的可训练 MLP。
- CrossModalAligner: 视觉/音频同方向表征 -> 可学线性映射，训练后跨模态 cos 提升。
继承 nn.Module（P0-2 train_step 由使用方/引擎驱动；本组件只提供可训练参数与 forward）。
生产 enabled=false：不挂统一训练，零启用。
"""
from __future__ import annotations
import torch
import torch.nn as nn


class LearnableDecoder(nn.Module):
    """统一表征 z[B,256] -> 视觉(B,128)/音频(B,2) 可训练重建。"""

    def __init__(self, unified_dim: int = 256, visual_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.visual_head = nn.Sequential(
            nn.Linear(unified_dim, hidden), nn.GELU(), nn.Linear(hidden, visual_dim))
        self.audio_head = nn.Sequential(
            nn.Linear(unified_dim, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def decode_visual(self, z): return self.visual_head(z)
    def decode_audio(self, z): return self.audio_head(z)


class CrossModalAligner(nn.Module):
    """视觉/音频同方向表征对齐：z_v -> z_a 方向的可学线性映射（无偏置，保尺度）。"""

    def __init__(self, unified_dim: int = 256):
        super().__init__()
        self.W = nn.Linear(unified_dim, unified_dim, bias=False)

    def forward(self, z_visual): return self.W(z_visual)
