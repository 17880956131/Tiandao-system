# -*- coding: utf-8 -*-
"""
SANA 风格 Transformer 块

包含：
- SANA Transformer 块 (带线性注意力)
- 多模态交叉注意力
- 支持多种配置
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)

try:
    from timm.models.layers import DropPath
except ImportError as e:
    _logger.debug("sana_blocks 执行失败: %s", e)
    # 简单的 DropPath 替代实现
    class DropPath(nn.Module):
        """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""
        def __init__(self, drop_prob=None):
            super(DropPath, self).__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.drop_prob == 0. or not self.training:
                return x
            keep_prob = 1 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()
            output = x.div(keep_prob) * random_tensor
            return output

from .sana import LiteLA, modulate


from common.L3_0_base.models_neural.mlp import MLP


class DWMlp(nn.Module):
    """
    深度可分离卷积 MLP
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: str = "gelu",
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        
        if act_layer == "gelu":
            act = nn.GELU(approximate="tanh")
        else:
            act = nn.SiLU()
        
        self.dw_conv = nn.Conv1d(
            hidden_features, hidden_features, kernel_size=3, padding=1, groups=hidden_features
        )
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = x.transpose(1, 2)
        x = self.dw_conv(x)
        x = x.transpose(1, 2)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MultiHeadCrossAttention(nn.Module):
    """
    多头交叉注意力
    
    用于条件与内容的融合
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        if qk_norm:
            from .sana import RMSNorm
            self.q_norm = RMSNorm(dim)
            self.k_norm = RMSNorm(dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        
        q = self.q_norm(self.q_proj(x))
        kv = self.kv_proj(cond).reshape(B, -1, 2, C)
        k, v = kv.unbind(2)
        
        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(k).reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        if mask is not None and mask.ndim == 2:
            mask = (1 - mask.to(q.dtype)) * -10000.0
            mask = mask.unsqueeze(1).unsqueeze(1)
        
        attn_output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
        )
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
        
        output = self.proj(attn_output)
        output = self.proj_drop(output)
        
        return output


class SanaBlock(nn.Module):
    """
    SANA Transformer 块
    
    包含：
    - 自注意力 (可选线性注意力)
    - 交叉注意力 (条件融合)
    - MLP
    - adaLN 条件调制
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        qk_norm: bool = False,
        cross_norm: bool = False,
        attn_type: str = "standard",
        cross_attn_type: str = "standard",
        ffn_type: str = "mlp",
        mlp_acts: Tuple[str, str, Optional[str]] = ("silu", "silu", None),
        linear_head_dim: int = 32,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        if attn_type == "linear":
            self.attn = LiteLA(
                hidden_size, hidden_size,
                heads=hidden_size // linear_head_dim,
                qk_norm=qk_norm
            )
        elif attn_type == "standard":
            # [修复 2026-08-17 懒加载死引用] hermes_transformer 无实现 → L8 降级 LiteLA
            try:
                from .hermes_transformer import GroupedQueryAttention
            except ImportError as e:
                _logger.debug("__init__ 执行失败: %s", e)
                print("⚠ hermes_transformer 不可用，降级 LiteLA")
                self.attn = LiteLA(
                    hidden_size, hidden_size,
                    heads=hidden_size // linear_head_dim,
                    qk_norm=qk_norm
                )
            else:
                self.attn = GroupedQueryAttention(
                    hidden_size, num_heads=num_heads, qk_norm=qk_norm
                )
        else:
            raise ValueError(f"Unknown attention type: {attn_type}")
        
        self.cross_attn = MultiHeadCrossAttention(
            hidden_size, num_heads, qk_norm=cross_norm
        )
        
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        if ffn_type == "dwmlp":
            self.mlp = DWMlp(
                in_features=hidden_size,
                hidden_features=int(hidden_size * mlp_ratio),
                act_layer=mlp_acts[0],
            )
        else:
            self.mlp = MLP(
                in_features=hidden_size,
                hidden_features=int(hidden_size * mlp_ratio),
                act_layer=mlp_acts[0],
            )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.scale_shift_table = nn.Parameter(
            torch.randn(6, hidden_size) / hidden_size**0.5
        )
    
    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + t.reshape(B, 6, C)
        ).chunk(6, dim=1)
        
        x = x + self.drop_path(
            gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        )
        
        x = x + self.cross_attn(x, y, mask)
        
        x = x + self.drop_path(
            gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        )
        
        return x
