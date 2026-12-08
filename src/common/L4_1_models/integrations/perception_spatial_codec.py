# -*- coding: utf-8 -*-
"""感知空间编解码器（P923，registered/disabled，零启用）。

设计（对齐 unified_latent [B,256]，无维度偏离）：
- 编码方向：感知(视觉空间位置 / 音频ITD-ILD) -> 统一空间表征 z[B,256]
- 解码方向：z[B,256] -> 感知重建(视觉特征估计 / 音频线索估计)
规则 Y：固定线性投影 + P922 正弦位置编码 = 确定性机械逻辑 -> 钢印化，无参数，is_trainable=False。
生产 enabled=false：不挂载，现有视觉/音频链行为零回归。
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn

from common.L4_1_models.sensory.visual_spatial_encoder import VisualSpatialEncoder


class PerceptionSpatialCodec(nn.Module):
    """感知空间编解码器（256D 统一空间表征，固定投影，无参数可学）。"""

    UNIFIED_DIM = 256

    def __init__(self, visual_dim: int = 128, coord_scale: float = 8.0, seed: int = 0, vf_norm: str = "none"):
        super().__init__()
        self.visual_dim = visual_dim
        self.vf_norm = vf_norm          # 'none' | 'layer'（配置化选择，不硬编码）
        self.enc = VisualSpatialEncoder(d_model=visual_dim, coord_scale=coord_scale)
        # 固定投影（seed 固定 buffer，非可学参数）：视觉 128->256，音频 2->256
        g = torch.Generator().manual_seed(seed)
        # [P951] 正交化 P_v（QR economy 取前 visual_dim 列，零填充至 256）：
        #   P_v P_vᵀ = I_visual_dim，decode 重建误差 1.4824→0；确定性钢印。
        _Pv = torch.randn(visual_dim, self.UNIFIED_DIM, generator=g) / math.sqrt(visual_dim)
        _Q, _ = torch.linalg.qr(_Pv)
        _Pv_ortho = torch.zeros_like(_Pv)
        _Pv_ortho[:, :visual_dim] = _Q[:, :visual_dim]
        self.register_buffer("P_v", _Pv_ortho)
        self.register_buffer("P_a", torch.randn(2, self.UNIFIED_DIM, generator=g) / math.sqrt(2))

    @property
    def is_trainable(self) -> bool:
        return False  # 钢印

    def _norm_vf(self, vf: torch.Tensor) -> torch.Tensor:
        if self.vf_norm == "layer" and vf.shape[-1] == self.visual_dim:
            return torch.nn.functional.layer_norm(vf, (self.visual_dim,))
        return vf

    # ── 编码方向 ──
    def encode_visual(self, vf: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        pos = self.enc.forward(gx, gy)                 # (B,128)
        base = self._norm_vf(vf) if vf.shape[-1] == self.visual_dim else torch.zeros(*vf.shape[:-1], self.visual_dim)
        z = (base + pos) @ self.P_v                    # (B,256)
        return z

    def encode_audio(self, itd_us: torch.Tensor, ild_db: torch.Tensor) -> torch.Tensor:
        itd = itd_us / 250.0; ild = ild_db / 6.0       # 归一化
        a = torch.stack([itd, ild], dim=-1).float()    # (B,2)
        return a @ self.P_a                             # (B,256)

    # ── 解码方向（转置投影重建）──
    def decode_visual(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.P_v.t()                         # (B,128)

    def decode_audio(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.P_a.t()                         # (B,2)
