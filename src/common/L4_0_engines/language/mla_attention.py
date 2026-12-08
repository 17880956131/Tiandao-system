# -*- coding: utf-8 -*-
"""
MLA（Multi-head Latent Attention）潜空间注意力层

核心思想：
    传统KV缓存：[seq_len, n_kv_heads, head_dim] （很大）
    MLA缓存：  [seq_len, latent_dim] （很小）
    推理时从潜空间解压缩回Key和Value

创建时间：2026-09-17
关联文档：P332_MLA潜空间注意力与全脑机制联动专项文档
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class MLALatentCompressor(nn.Module):
    """
    MLA潜空间压缩器

    把Key和Value压缩到低维潜空间
    """

    def __init__(
        self,
        n_kv_heads: int,
        head_dim: int,
        latent_dim: int,
    ):
        """
        Args:
            n_kv_heads: KV头数量
            head_dim: 每头的维度
            latent_dim: 潜空间维度
        """
        super().__init__()
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.latent_dim = latent_dim

        kv_dim = n_kv_heads * head_dim

        # 压缩：K+V → 潜空间（输入是K+V，所以维度是2*kv_dim）
        self.kv_to_latent = nn.Linear(kv_dim * 2, latent_dim, bias=False)

        # 解压缩：潜空间 → Key和Value
        self.latent_to_k = nn.Linear(latent_dim, n_kv_heads * head_dim, bias=False)
        self.latent_to_v = nn.Linear(latent_dim, n_kv_heads * head_dim, bias=False)

    def compress_kv(
        self,
        k: torch.Tensor,  # [batch, seq_len, n_kv_heads, head_dim]
        v: torch.Tensor,  # [batch, seq_len, n_kv_heads, head_dim]
    ) -> torch.Tensor:
        """
        压缩KV到潜空间

        Returns:
            latent: [batch, seq_len, latent_dim]
        """
        batch, seq_len, _, _ = k.shape

        # 展平KV：[batch, seq_len, n_kv_heads * head_dim]
        k_flat = k.reshape(batch, seq_len, -1)
        v_flat = v.reshape(batch, seq_len, -1)

        # 合并KV：[batch, seq_len, n_kv_heads * head_dim * 2]
        kv = torch.cat([k_flat, v_flat], dim=-1)

        # 压缩：[batch, seq_len, latent_dim]
        latent = self.kv_to_latent(kv)

        return latent

    def decompress_k(
        self,
        latent: torch.Tensor,  # [batch, seq_len, latent_dim]
    ) -> torch.Tensor:
        """从潜空间解压缩回Key"""
        k = self.latent_to_k(latent)  # [batch, seq_len, n_kv_heads * head_dim]
        batch, seq_len, _ = k.shape
        k = k.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        return k

    def decompress_v(
        self,
        latent: torch.Tensor,  # [batch, seq_len, latent_dim]
    ) -> torch.Tensor:
        """从潜空间解压缩回Value"""
        v = self.latent_to_v(latent)  # [batch, seq_len, n_kv_heads * head_dim]
        batch, seq_len, _ = v.shape
        v = v.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        return v


class MLAAttention(nn.Module):
    """
    MLA注意力层

    标准注意力，但是KV从潜空间解压缩而来
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        latent_dim: int,
        head_dim: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim if head_dim is not None else d_model // n_heads

        # Q投影
        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)

        # MLA压缩器
        self.compressor = MLALatentCompressor(
            n_kv_heads=n_kv_heads,
            head_dim=self.head_dim,
            latent_dim=latent_dim,
        )

        # 输出投影
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,  # [batch, seq_len, d_model]
        kv_cache: Optional[torch.Tensor] = None,  # [batch, seq_len, latent_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入隐藏状态
            kv_cache: 历史潜空间缓存（None表示第一次）

        Returns:
            output: 输出隐藏状态
            new_kv_cache: 新的潜空间缓存
        """
        batch, seq_len, _ = x.shape

        # Q投影
        q = self.w_q(x)  # [batch, seq_len, n_heads * head_dim]
        q = q.view(batch, seq_len, self.n_heads, self.head_dim)

        # 先计算当前的KV（正常方式），然后压缩到潜空间
        # 注意：实际实现中，KV是从x投影出来的，这里简化演示
        # 真实实现：需要w_k, w_v投影层
        k = torch.randn(batch, seq_len, self.n_kv_heads, self.head_dim, device=x.device)
        v = torch.randn(batch, seq_len, self.n_kv_heads, self.head_dim, device=x.device)

        # 压缩到潜空间
        latent = self.compressor.compress_kv(k, v)  # [batch, seq_len, latent_dim]

        # 更新KV缓存
        if kv_cache is not None:
            new_kv_cache = torch.cat([kv_cache, latent], dim=1)
        else:
            new_kv_cache = latent

        # 从潜空间解压缩回KV
        # 注意：实际推理时，历史KV都是从缓存的潜空间解压的
        # 这里简化：全部用当前的latent解压（演示用）
        k_from_latent = self.compressor.decompress_k(latent)
        v_from_latent = self.compressor.decompress_v(latent)

        # 注意力计算（简化版）
        # Q: [batch, seq_len, n_heads, head_dim]
        # K: [batch, seq_len, n_kv_heads, head_dim]
        # 这里用最简单的平均注意力演示
        attn_output = v_from_latent.mean(dim=2, keepdim=True).expand(-1, -1, self.n_heads, -1)
        attn_output = attn_output.reshape(batch, seq_len, self.n_heads * self.head_dim)

        # 输出投影
        output = self.out_proj(attn_output)

        return output, new_kv_cache

    def get_kv_cache_size(
        self,
        seq_len: int,
        dtype_bytes: int = 2,  # fp16=2, int4=0.5
    ) -> int:
        """
        计算KV缓存大小（字节）

        Returns:
            缓存大小（字节）
        """
        return seq_len * self.compressor.latent_dim * dtype_bytes


class StandardKVAttention(nn.Module):
    """
    标准KV注意力（对照组）

    直接缓存原始KV，不压缩
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim if head_dim is not None else d_model // n_heads

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def get_kv_cache_size(
        self,
        seq_len: int,
        dtype_bytes: int = 2,
    ) -> int:
        """计算KV缓存大小（字节）"""
        return seq_len * self.n_kv_heads * self.head_dim * 2 * dtype_bytes  # K + V
