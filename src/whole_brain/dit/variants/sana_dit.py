"""Sana DiT 变体模块 — 从 Sana-main 提取并适配天道系统

提供 Sana 模型的高质量 DiT（Diffusion Transformer）组件：
  - modulate / t2i_modulate: AdaLN 调制函数（移位+缩放）
  - QKNormCrossAttention: 带 QK Norm 的交叉注意力
  - LiteLAAttention: 轻量线性注意力（降低长序列复杂度）
  - SanaDiTBlock: Sana 风格的 DiT 块（自注意力 + 交叉注意力 + FFN）

来源: Sana-main/diffusion/model/nets/sana_blocks.py (Apache 2.0)
适配: 移除 xformers/timm 硬依赖，增加 CPU 兼容，解耦 Sana 特定结构
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════
# AdaLN 调制函数
# ═══════════════════════════════════════════════

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN 调制：x * (1 + scale) + shift

    Args:
        x: 输入 (B, N, C)
        shift: 移位 (B, C)
        scale: 缩放 (B, C)

    Returns:
        调制后的输出 (B, N, C)
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def t2i_modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """T2I 调制（支持 x 为 3D 张量 (B, N, C) 或 2D 张量）

    Args:
        x: 输入 (B, N, C) 或 (B, C)
        shift: 移位 (B, C)
        scale: 缩放 (B, C)

    Returns:
        调制后的输出
    """
    if x.ndim == 3 and shift.ndim == 2:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return x * (1 + scale) + shift


# ═══════════════════════════════════════════════
# RMSNorm（本地轻量实现，避免外部依赖）
# ═══════════════════════════════════════════════

class _RMSNorm(nn.Module):
    """轻量 RMSNorm 实现"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), normalized_shape=(x.shape[-1],), weight=self.weight.float(), eps=self.eps).to(x.dtype)


# ═══════════════════════════════════════════════
# 带 QK Norm 的交叉注意力
# ═══════════════════════════════════════════════

class QKNormCrossAttention(nn.Module):
    """带 QK Norm 的交叉注意力

    对 query 和 key 分别做 RMSNorm 后再计算注意力，
    可以稳定训练并提升生成质量。

    Args:
        d_model: 模型维度
        num_heads: 注意力头数
        attn_drop: 注意力 dropout
        proj_drop: 投影 dropout
        qk_norm: 是否启用 QK Norm
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, d_model * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_drop)

        if qk_norm:
            self.q_norm = _RMSNorm(d_model, eps=1e-6)
            self.k_norm = _RMSNorm(d_model, eps=1e-6)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播

        Args:
            x: 查询 (B, N, C)
            cond: 条件/键值 (B, M, C)
            mask: 注意力掩码 (B, M) 或 (B, N, M)

        Returns:
            注意力输出 (B, N, C)
        """
        B, N, C = x.shape

        q = self.q_linear(x)
        kv = self.kv_linear(cond).view(B, -1, 2, C)
        k, v = kv.unbind(2)

        q = self.q_norm(q).view(B, -1, self.num_heads, self.head_dim)
        k = self.k_norm(k).view(B, -1, self.num_heads, self.head_dim)
        v = v.view(B, -1, self.num_heads, self.head_dim)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            if mask.ndim == 2:
                mask = (1 - mask.to(q.dtype)) * -10000.0
                mask = mask[:, None, None].repeat(1, self.num_heads, N, 1)

        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
        )
        x = x.transpose(1, 2).contiguous()
        x = x.view(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


# ═══════════════════════════════════════════════
# 轻量线性注意力（LiteLA）
# ═══════════════════════════════════════════════

class LiteLAAttention(nn.Module):
    """轻量线性注意力（Lightweight Linear Attention）

    基于线性注意力的近似，将 O(N²) 复杂度降为 O(N)。
    适合长序列（高分辨率图像/长视频）的注意力计算。

    核心思想：使用特征映射 φ 将 Q, K 映射到非负空间，
    然后用矩阵结合律计算：softmax(QK^T)V ≈ φ(Q)(φ(K)^T V)

    Args:
        dim: 输入维度
        num_heads: 注意力头数
        qkv_bias: QKV 是否带偏置
        qk_norm: 是否启用 QK Norm
        eps: 数值稳定 epsilon
    """

    PAD_VAL = 1

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        if qk_norm:
            self.q_norm = _RMSNorm(self.head_dim, eps=1e-5)
            self.k_norm = _RMSNorm(self.head_dim, eps=1e-5)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入 (B, N, C)

        Returns:
            输出 (B, N, C)
        """
        B, N, C = x.shape

        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # 线性注意力：使用正特征映射（ReLU + 1 平移）
        q = F.relu(q) + self.PAD_VAL
        k = F.relu(k) + self.PAD_VAL

        # 计算 KV 矩阵和 K 的累加（用于归一化）
        # k: (B, H, N, D), v: (B, H, N, D)
        k_cumsum = k.sum(dim=-2)  # (B, H, D)
        D = torch.einsum("bhnd,bhd->bhn", q, k_cumsum.type_as(q))  # (B, H, N)
        D = 1.0 / (D + self.eps)

        # 线性注意力计算：Q @ (K^T @ V)
        # K^T @ V: (B, H, D, N) @ (B, H, N, D) = (B, H, D, D)
        kv = torch.matmul(k.transpose(-2, -1), v)  # (B, H, D, D)
        # Q @ KV: (B, H, N, D) @ (B, H, D, D) = (B, H, N, D)
        z = torch.matmul(q, kv)  # (B, H, N, D)

        # 归一化
        x = z * D.unsqueeze(-1)  # (B, H, N, D)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        return x


# ═══════════════════════════════════════════════
# Sana DiT Block
# ═══════════════════════════════════════════════

class SanaDiTBlock(nn.Module):
    """Sana 风格的 DiT（Diffusion Transformer）块

    结构：
      1. AdaLN 调制 → 自注意力（可选 LiteLA）
      2. AdaLN 调制 → 交叉注意力（条件注入）
      3. AdaLN 调制 → FFN（SwiGLU）

    Args:
        hidden_size: 隐藏层维度
        num_heads: 注意力头数
        mlp_ratio: FFN 维度倍数
        cross_attn: 是否启用交叉注意力
        use_linear_attn: 是否使用轻量线性注意力
        qk_norm: 是否启用 QK Norm
        drop_path: 随机深度丢弃率
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        cross_attn: bool = True,
        use_linear_attn: bool = False,
        qk_norm: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.cross_attn = cross_attn
        self.use_linear_attn = use_linear_attn

        # ===== 自注意力 =====
        self.norm1 = _RMSNorm(hidden_size, eps=1e-6)
        if use_linear_attn:
            self.self_attn = LiteLAAttention(
                dim=hidden_size,
                num_heads=num_heads,
                qkv_bias=True,
                qk_norm=qk_norm,
            )
        else:
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=num_heads,
                batch_first=True,
            )

        # ===== 交叉注意力 =====
        if cross_attn:
            self.norm2 = _RMSNorm(hidden_size, eps=1e-6)
            self.cross_attn = QKNormCrossAttention(
                d_model=hidden_size,
                num_heads=num_heads,
                qk_norm=qk_norm,
            )

        # ===== FFN (SwiGLU) =====
        self.norm3 = _RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp_gate = nn.Linear(hidden_size, mlp_hidden)
        self.mlp_up = nn.Linear(hidden_size, mlp_hidden)
        self.mlp_down = nn.Linear(mlp_hidden, hidden_size)

        # ===== AdaLN 调制参数 =====
        # 自注意力 + 交叉注意力 + FFN 各需要 shift + scale + gate = 3 个
        n_modulations = 9 if cross_attn else 6
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size * n_modulations),
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入 (B, N, C)
            t: 时间步嵌入 (B, C)
            cond: 条件 (B, M, C)，交叉注意力用
            cond_mask: 条件掩码 (B, M)

        Returns:
            输出 (B, N, C)
        """
        # AdaLN 调制参数
        ada_out = self.adaLN_modulation(t).chunk(
            9 if self.cross_attn else 6, dim=-1
        )

        if self.cross_attn:
            shift_msa, scale_msa, gate_msa = ada_out[0], ada_out[1], ada_out[2]
            shift_cross, scale_cross, gate_cross = ada_out[3], ada_out[4], ada_out[5]
            shift_mlp, scale_mlp, gate_mlp = ada_out[6], ada_out[7], ada_out[8]
        else:
            shift_msa, scale_msa, gate_msa = ada_out[0], ada_out[1], ada_out[2]
            shift_mlp, scale_mlp, gate_mlp = ada_out[3], ada_out[4], ada_out[5]
            shift_cross = scale_cross = gate_cross = 0

        # 自注意力
        residual = x
        x = self.norm1(x)
        x = t2i_modulate(x, shift_msa, scale_msa)
        if self.use_linear_attn:
            attn_out = self.self_attn(x)
        else:
            attn_out, _ = self.self_attn(x, x, x)
        x = residual + self.drop_path(gate_msa.unsqueeze(1) * attn_out)

        # 交叉注意力
        if self.cross_attn and cond is not None:
            residual = x
            x = self.norm2(x)
            x = t2i_modulate(x, shift_cross, scale_cross)
            cross_out = self.cross_attn(x, cond, mask=cond_mask)
            x = residual + self.drop_path(gate_cross.unsqueeze(1) * cross_out)

        # FFN (SwiGLU)
        residual = x
        x = self.norm3(x)
        x = t2i_modulate(x, shift_mlp, scale_mlp)
        gate = F.silu(self.mlp_gate(x))
        up = self.mlp_up(x)
        mlp_out = self.mlp_down(gate * up)
        x = residual + self.drop_path(gate_mlp.unsqueeze(1) * mlp_out)

        return x


# ═══════════════════════════════════════════════
# DropPath（随机深度）
# ═══════════════════════════════════════════════

from common.L4_1_models.transformer.variants.sana_blocks import DropPath
