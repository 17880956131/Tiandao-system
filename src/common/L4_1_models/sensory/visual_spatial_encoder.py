# -*- coding: utf-8 -*-
"""视觉空间编码器（P922，registered/disabled，零启用）。

规则 Y 判据：网格坐标→位置向量 = 确定性机械逻辑（错不起/无需泛化）→ 钢印化，
固定正弦位置编码（Sinusoidal），requires_grad 恒 False，is_trainable=False。

职责：把归一化网格坐标 (gx, gy)∈[-1,1] 编码为 d_model 维位置向量，
可与视觉特征相加/拼接，使"视觉特征携带空间位置信息"。
不改动 VisionEncoderL425 现有行为；生产 enabled=false 时不挂载。
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class VisualSpatialEncoder(nn.Module):
    """固定正弦空间位置编码器（无参数，纯函数映射）。

    encode(gx, gy) -> (..., d_model) 位置向量；与输入无关，只由坐标决定。
    """

    def __init__(self, d_model: int = 128, coord_scale: float = 8.0):
        super().__init__()
        assert d_model % 4 == 0, "d_model 须为 4 的倍数（gx/gy 各占一半）"
        self.d_model = d_model
        # 固定相位倍率（钢印常量，非可学参数）：归一化坐标[-1,1]扫过 ~coord_scale 个相位，
        # 使左右/中位置向量充分去相关（判据①可区分性）。
        self.coord_scale = coord_scale
        # 注册为 buffer（不参与训练，随设备迁移但无梯度）
        self.register_buffer("_dummy", torch.zeros(1), persistent=False)

    @property
    def is_trainable(self) -> bool:  # 钢印：永不可学
        return False

    def encode_axis(self, coord: torch.Tensor, half: int) -> torch.Tensor:
        """单轴正弦编码：coord(...,) -> (..., half)。"""
        freq = torch.exp(
            torch.arange(0, half, 2, device=coord.device, dtype=torch.float32)
            * (-math.log(10000.0) / half)
        )
        ang = (coord.unsqueeze(-1).float() * self.coord_scale) * freq
        out = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)
        return out.reshape(*coord.shape, half)

    def forward(self, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        """gx, gy: (B,) 归一化坐标 ∈[-1,1]。返回 (B, d_model) 位置向量。"""
        half = self.d_model // 2
        ex = self.encode_axis(gx.float(), half)
        ey = self.encode_axis(gy.float(), half)
        return torch.cat([ex, ey], dim=-1)

    def fuse(self, visual_features: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        """把位置向量加到视觉特征上（广播）。visual_features (B, F)，F==d_model。"""
        return visual_features + self.forward(gx, gy)
