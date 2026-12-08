# -*- coding: utf-8 -*-
"""
MLA层间潜空间共享机制

核心思想：
    不同循环层的潜空间是高度相关的
    不需要每层都存完整的latent
    只需要：
        1. 一个公共基础潜空间（所有层共享）
        2. 每层一个很小的残差（层特定的微调）

这样：
    传统：N层 × latent_dim = N × latent_dim
    共享：1 × latent_dim + N × residual_dim
    当 residual_dim << latent_dim 时，就能大幅节省KV缓存

创建时间：2026-09-17
关联文档：P332_MLA潜空间注意力与全脑机制联动专项文档
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple


class LayerSharedLatentCache(nn.Module):
    """
    层间潜空间共享缓存

    把多层的潜空间压缩成：基础潜空间 + 层残差
    """

    def __init__(
        self,
        num_layers: int,
        latent_dim: int,
        residual_dim: int = 8,  # 层残差维度，很小
    ):
        """
        Args:
            num_layers: 层数
            latent_dim: 单层潜空间维度
            residual_dim: 层残差维度（远小于latent_dim）
        """
        super().__init__()
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.residual_dim = residual_dim

        # 层残差投影：从latent_dim投影到residual_dim
        self.layer_residual_proj = nn.Linear(latent_dim, residual_dim, bias=False)

        # 层残差恢复：从residual_dim恢复回latent_dim
        self.layer_residual_recover = nn.Linear(residual_dim, latent_dim, bias=False)

    def compress_layers(
        self,
        layer_latents: torch.Tensor,  # [batch, seq_len, num_layers, latent_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        把多层潜空间压缩成：基础潜空间 + 层残差

        Args:
            layer_latents: 每一层的潜空间

        Returns:
            base_latent: 基础潜空间 [batch, seq_len, latent_dim]
            layer_residuals: 层残差 [batch, seq_len, num_layers, residual_dim]
        """
        # 计算基础潜空间：所有层的平均
        base_latent = layer_latents.mean(dim=2)  # [batch, seq_len, latent_dim]

        # 计算层残差：每层减去基础，再投影到低维
        residuals = layer_latents - base_latent.unsqueeze(2)  # [batch, seq_len, num_layers, latent_dim]
        layer_residuals = self.layer_residual_proj(residuals)  # [batch, seq_len, num_layers, residual_dim]

        return base_latent, layer_residuals

    def decompress_layers(
        self,
        base_latent: torch.Tensor,  # [batch, seq_len, latent_dim]
        layer_residuals: torch.Tensor,  # [batch, seq_len, num_layers, residual_dim]
    ) -> torch.Tensor:
        """
        从基础潜空间 + 层残差，恢复每一层的潜空间
        """
        # 恢复层残差：从低维恢复回latent_dim
        recovered_residuals = self.layer_residual_recover(layer_residuals)  # [batch, seq_len, num_layers, latent_dim]

        # 恢复每一层的潜空间
        layer_latents = base_latent.unsqueeze(2) + recovered_residuals  # [batch, seq_len, num_layers, latent_dim]

        return layer_latents

    def get_cache_size(
        self,
        seq_len: int,
        dtype_bytes: int = 2,
    ) -> int:
        """
        计算共享缓存大小（字节）

        Returns:
            缓存大小（字节）
        """
        # 基础潜空间：seq_len × latent_dim
        base_size = seq_len * self.latent_dim * dtype_bytes

        # 层残差：seq_len × num_layers × residual_dim
        residual_size = seq_len * self.num_layers * self.residual_dim * dtype_bytes

        return base_size + residual_size

    def get_traditional_size(
        self,
        seq_len: int,
        dtype_bytes: int = 2,
    ) -> int:
        """计算传统方式（每层都存完整latent）的大小"""
        return seq_len * self.num_layers * self.latent_dim * dtype_bytes


class LoopSharedLatentCache(nn.Module):
    """
    循环间潜空间共享缓存

    不同循环次数的潜空间也是高度相关的
    把循环间的潜空间也压缩一下
    """

    def __init__(
        self,
        num_loops: int,
        latent_dim: int,
        loop_residual_dim: int = 4,  # 循环残差维度，更小
    ):
        super().__init__()
        self.num_loops = num_loops
        self.latent_dim = latent_dim
        self.loop_residual_dim = loop_residual_dim

        # 循环残差投影
        self.loop_residual_proj = nn.Linear(latent_dim, loop_residual_dim, bias=False)

        # 循环残差恢复
        self.loop_residual_recover = nn.Linear(loop_residual_dim, latent_dim, bias=False)

    def get_cache_size(
        self,
        seq_len: int,
        dtype_bytes: int = 2,
    ) -> int:
        """
        计算循环间共享缓存大小

        传统：num_loops × seq_len × latent_dim
        共享：1 × seq_len × latent_dim + num_loops × seq_len × loop_residual_dim
        """
        base_size = seq_len * self.latent_dim * dtype_bytes
        residual_size = seq_len * self.num_loops * self.loop_residual_dim * dtype_bytes
        return base_size + residual_size

    def get_traditional_size(
        self,
        seq_len: int,
        dtype_bytes: int = 2,
    ) -> int:
        """传统方式大小"""
        return seq_len * self.num_loops * self.latent_dim * dtype_bytes
