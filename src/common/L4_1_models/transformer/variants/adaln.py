# -*- coding: utf-8 -*-
"""
自适应层归一化 (adaLN) 与条件调制

来自 SANA 项目的条件生成关键技术
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class TimestepEmbedder(nn.Module):
    """
    时间步嵌入器
    
    将时间步转换为向量嵌入，用于条件生成
    """
    
    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: float = 10000.0,
    ):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period
        
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
    
    def timestep_embedding(self, t: torch.Tensor, dim: int, max_period: float):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size, self.max_period)
        t_emb = self.mlp(t_freq)
        return t_emb


class CaptionEmbedder(nn.Module):
    """
    文本/条件嵌入器
    
    将条件信息（如文本描述）嵌入为向量
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        uncond_prob: float = 0.1,
        act_layer: str = "silu",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.uncond_prob = uncond_prob
        
        act_layer = nn.GELU if act_layer == "gelu" else nn.SiLU
        self.text_embedder = nn.Sequential(
            nn.Linear(in_channels, hidden_size),
            act_layer(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        self.register_buffer("y_embedding", torch.randn(1, in_channels))
    
    def forward(self, y: torch.Tensor, force_drop_ids: Optional[torch.Tensor] = None):
        if force_drop_ids is None:
            drop_ids = torch.rand(y.shape[0], device=y.device) < self.uncond_prob
        else:
            drop_ids = force_drop_ids == 1
        
        if drop_ids.any():
            y[drop_ids] = self.y_embedding
        
        y_emb = self.text_embedder(y)
        return y_emb


class AdaLNModulation(nn.Module):
    """
    adaLN 条件调制器
    
    将时间步和条件信息转换为调制参数
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_modulations: int = 6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modulations = num_modulations
        
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, num_modulations * hidden_size, bias=True),
        )
        
        self.scale_shift_table = nn.Parameter(
            torch.randn(num_modulations, hidden_size) / hidden_size**0.5
        )
    
    def forward(
        self,
        t_emb: torch.Tensor,
        y_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        if y_emb is not None:
            t_emb = t_emb + y_emb
        
        mods = self.modulation(t_emb)
        B = mods.shape[0]
        
        scale_shifts = self.scale_shift_table[None] + mods.reshape(B, self.num_modulations, self.hidden_size)
        return scale_shifts.chunk(self.num_modulations, dim=1)


class PatchEmbedAdaln(nn.Module):
    """
    图像到 Patch 嵌入
    
    将图像或特征图转换为序列令牌
    """
    
    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 4,
        embed_dim: int = 1152,
        norm_layer: Optional[nn.Module] = None,
        flatten: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.flatten = flatten
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x


# [2026-07-31 P0-fix] 历史别名
# 类名从 PatchEmbed 演化为 PatchEmbedAdaln, 添加别名保持向后兼容
PatchEmbed = PatchEmbedAdaln


class FinalLayer(nn.Module):
    """
    最终输出层
    
    将 Transformer 输出转换回原始空间
    """
    
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        out_channels: int,
    ):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(t_emb).chunk(2, dim=1)
        x = self.norm_final(x) * (1 + scale) + shift
        x = self.linear(x)
        return x
