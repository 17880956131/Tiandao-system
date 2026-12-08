# -*- coding: utf-8 -*-
"""
SANA 风格注意力机制实现

包含：
- 线性注意力 (Linear Attention)
- 轻量级注意力 (LiteLA)
- 支持多种注意力类型的统一接口
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


from common.L3_0_base import BaseModule
def modulate(x, shift, scale):
    """
    条件调制函数
    
    Args:
        x: 输入张量 [B, N, C]
        shift: 偏移量 [B, C]
        scale: 缩放因子 [B, C]
    
    Returns:
        调制后的张量
    """
    return x * (1 + scale) + shift


from common.L4_1_models.transformer.components.components import RMSNorm


class LiteLA(nn.Module):
    """
    轻量级线性注意力 (Lightweight Linear Attention)
    
    来自 SANA 项目，复杂度 O(N) 而非 O(N²)
    特别适合高分辨率输入
    """
    
    def __init__(
        self,
        dim: int,
        out_dim: Optional[int] = None,
        heads: int = 8,
        eps: float = 1e-8,
        qk_norm: bool = False,
    ):
        super().__init__()
        out_dim = out_dim or dim
        self.dim = dim
        self.out_dim = out_dim
        self.heads = heads
        self.eps = eps
        
        self.head_dim = dim // heads
        assert self.head_dim * heads == dim, "dim must be divisible by heads"
        
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, out_dim, bias=True)
        
        if qk_norm:
            self.q_norm = RMSNorm(dim)
            self.k_norm = RMSNorm(dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        
        q = self.q_norm(self.q_proj(x))
        k = self.k_norm(self.k_proj(x))
        v = self.v_proj(x)
        
        q = q.reshape(B, N, self.heads, self.head_dim)
        k = k.reshape(B, N, self.heads, self.head_dim)
        v = v.reshape(B, N, self.heads, self.head_dim)
        
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        q = F.relu(q) + 1e-6
        k = F.relu(k) + 1e-6
        
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(-1)
            k = k * mask
            v = v * mask
        
        k_sum = k.sum(dim=-2, keepdim=True)
        normalizer = 1 / (torch.einsum("bhnd,bhd->bhn", q, k_sum) + self.eps)
        
        k_times_v = torch.einsum("bhnd,bhne->bhde", k, v)
        attn_output = torch.einsum("bhnd,bhde,bhn->bhn e", q, k_times_v, normalizer)
        attn_output = attn_output.reshape(B, N, C)
        
        output = self.out_proj(attn_output)
        return output


class LinearAttentionWithRope(nn.Module):
    """RoPE 增强线性注意力 — 注入位置信息到 O(N) 注意力
    
    基础: LiteLA 的 ReLU核函数 + Σ(k⊗v) 技巧
    增强: RoPE 旋转位置编码——对 Q 和 K 做频域旋转
    
    只对 Q 和 K 做旋转，不对 V 做旋转。
    """
    
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        eps: float = 1e-8,
        max_seq_len: int = 4096,
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.eps = eps
        self.head_dim = dim // heads
        self.max_seq_len = max_seq_len
        
        assert self.head_dim * heads == dim, "dim must be divisible by heads"
        
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        
        self.register_buffer(
            "cos_cached", None, persistent=False,
        )
        self.register_buffer(
            "sin_cached", None, persistent=False,
        )
    
    def _build_rope_cache(self, device: torch.device, dtype: torch.dtype):
        dim_rope = self.head_dim
        freq = 1.0 / (
            10000.0 ** (
                torch.arange(0, dim_rope, 2, device=device).float()
                / dim_rope
            )
        )
        positions = torch.arange(
            self.max_seq_len, device=device, dtype=torch.float,
        )
        angles = torch.outer(positions, freq)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1).to(dtype)
        sin = torch.sin(angles).repeat_interleave(2, dim=-1).to(dtype)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
    
    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)
    
    def _apply_rotary_pos_emb(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        return x * cos + self._rotate_half(x) * sin
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        device = x.device
        dtype = x.dtype
        
        if self.cos_cached is None or self.cos_cached.shape[0] < N:
            self._build_rope_cache(device, dtype)
        
        cos = self.cos_cached[:N].unsqueeze(0).unsqueeze(2)
        sin = self.sin_cached[:N].unsqueeze(0).unsqueeze(2)
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        q = q.reshape(B, N, self.heads, self.head_dim)
        k = k.reshape(B, N, self.heads, self.head_dim)
        v = v.reshape(B, N, self.heads, self.head_dim)
        
        q = self._apply_rotary_pos_emb(q, cos, sin)
        k = self._apply_rotary_pos_emb(k, cos, sin)
        
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        q = F.relu(q) + 1e-6
        k = F.relu(k) + 1e-6
        
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(-1)
            k = k * mask
            v = v * mask
        
        k_sum = k.sum(dim=-2, keepdim=True)
        normalizer = 1 / (
            torch.einsum("bhnd,bhd->bhn", q, k_sum.squeeze(-2)) + self.eps
        )
        
        k_times_v = torch.einsum("bhnd,bhne->bhde", k, v)
        attn_output = torch.einsum(
            "bhnd,bhde,bhn->bhne", q, k_times_v, normalizer,
        )
        attn_output = attn_output.reshape(B, N, C)
        
        output = self.out_proj(attn_output)
        return output


class AttentionRegistry(BaseModule):
    """
    注意力注册表 - 支持多种注意力类型切换
    """
    
    ATTENTION_TYPES = {
        "linear": LiteLA,
        "standard": nn.MultiheadAttention,
    }
    
    @classmethod
    def get_attention(cls, attn_type: str, **kwargs):
        if attn_type not in cls.ATTENTION_TYPES:
            raise ValueError(f"Unknown attention type: {attn_type}")
        return cls.ATTENTION_TYPES[attn_type](**kwargs)
