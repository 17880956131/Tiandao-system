#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强注意力机制模块
整合RoPE位置编码和低秩KV压缩优化
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RotaryPositionEmbedding(nn.Module):
    """
    旋转位置编码 (RoPE)
    来自LLaMA架构,提供更长的上下文处理能力
    """

    def __init__(self, dim: int, max_seq_len: int = 2048):
        """
        初始化RoPE

        Args:
            dim: 嵌入维度
            max_seq_len: 最大序列长度
        """
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len

        # 预计算频率
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

        # 预计算正弦和余弦
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        """构建缓存的正弦和余弦值"""
        t = torch.arange(seq_len, device=self.inv_freq.device,
                         dtype=self.inv_freq.dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # [seq_len, dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, dim]

        # 缓存
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device):
        """前向传播获取位置编码"""

        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)

        return (
            self.cos_cached[:seq_len].to(device),
            self.sin_cached[:seq_len].to(device)
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将输入张量旋转一半

    Args:
        x: 输入张量 [..., dim]

    Returns:
        旋转后的张量
    """
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    应用旋转位置编码到查询和键

    Args:
        q: 查询张量 [batch, heads, seq_len, head_dim]
        k: 键张量 [batch, heads, seq_len, head_dim]
        cos: 余弦编码 [seq_len, head_dim]
        sin: 正弦编码 [seq_len, head_dim]

    Returns:
        应用RoPE后的q和k
    """
    # 重塑cos和sin以匹配q和k的形状
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)

    # 应用旋转
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


class LowRankKVCompression(nn.Module):
    """
    低秩KV压缩
    来自Deep Seek MLA架构,减少KV缓存开销
    """

    def __init__(self, d_model: int = 128, compress_ratio: int = 4):
        """
        初始化低秩KV压缩

        Args:
            d_model: 模型维度
            compress_ratio: 压缩比例
        """
        super().__init__()
        self.compress_ratio = compress_ratio
        self.d_model = d_model
        self.compress_dim = d_model // compress_ratio

        # 压缩层:输入是拼接的K和V,所以是 d_model * 2
        self.kv_down_proj = nn.Linear(
            d_model * 2, self.compress_dim * 2)  # K和V共享压缩
        self.kv_up_proj = nn.Linear(self.compress_dim, d_model)

        # 初始化
        nn.init.xavier_uniform_(self.kv_down_proj.weight)
        nn.init.xavier_uniform_(self.kv_up_proj.weight)

    def forward(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        压缩和解压K和V

        Args:
            k: 键张量 [batch, seq_len, d_model]
            v: 值张量 [batch, seq_len, d_model]

        Returns:
            压缩后的k和v
        """
        # 拼接K和V
        kv = torch.cat([k, v], dim=-1)  # [batch, seq_len, d_model * 2]

        # 压缩
        # [batch, seq_len, compress_dim * 2]
        kv_compressed = self.kv_down_proj(kv)

        # 分割K和V的压缩表示
        k_compressed, v_compressed = kv_compressed.chunk(2, dim=-1)

        # 解压(如果在推理时需要完整K和V)
        if self.training:
            k_restored = self.kv_up_proj(k_compressed)
            v_restored = self.kv_up_proj(v_compressed)
            return k_restored, v_restored

        return k_compressed, v_compressed

    def compress_kv(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        仅压缩K和V,不解压

        Args:
            k: 键张量 [batch, seq_len, d_model] 或 [batch * seq_len, d_model]
            v: 值张量 [batch, seq_len, d_model] 或 [batch * seq_len, d_model]

        Returns:
            压缩后的k和v
        """
        # 保存原始形状
        is_3d = len(k.shape) == 3

        if is_3d:
            # 展平为 [batch * seq_len, d_model]
            batch_size, seq_len, d_model = k.shape
            k = k.reshape(-1, d_model)
            v = v.reshape(-1, d_model)

        # 拼接K和V
        kv = torch.cat([k, v], dim=-1)  # [batch * seq_len, d_model * 2]

        # 压缩
        # [batch * seq_len, compress_dim * 2]
        kv_compressed = self.kv_down_proj(kv)

        # 分割K和V的压缩表示
        k_compressed, v_compressed = kv_compressed.chunk(2, dim=-1)

        if is_3d:
            # 恢复原始形状
            k_compressed = k_compressed.reshape(batch_size, seq_len, -1)
            v_compressed = v_compressed.reshape(batch_size, seq_len, -1)

        return k_compressed, v_compressed


class EnhancedCognitiveAttention(nn.Module):
    """
    增强版认知注意力
    整合RoPE位置编码和低秩KV压缩
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        compress_ratio: int = 4,
        max_seq_len: int = 2048,
        dropout: float = 0.1
    ):
        """
        初始化增强版认知注意力

        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            compress_ratio: KV压缩比例
            max_seq_len: 最大序列长度
            dropout: Dropout概率
        """
        super().__init__()

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.compress_ratio = compress_ratio
        self.compress_dim = d_model // compress_ratio  # 压缩后的总维度

        # 确保compress_dim能被n_heads整除
        assert self.compress_dim % n_heads == 0, "compress_dim must be divisible by n_heads"
        self.compress_per_head = self.compress_dim // n_heads

        # RoPE位置编码(应用于压缩后的维度)
        self.rope = RotaryPositionEmbedding(
            self.compress_per_head, max_seq_len)

        # QKV投影:Q和K都压缩到相同维度
        self.q_proj = nn.Linear(d_model, self.compress_dim)
        self.kv_proj = nn.Linear(d_model, self.compress_dim * 2)  # K和V共享压缩
        # 输出投影
        self.o_proj = nn.Linear(self.compress_dim, d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 缩放因子
        self.scale = 1.0 / math.sqrt(self.compress_per_head)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        use_compression: bool = True
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch, seq_len, d_model]
            mask: 注意力掩码 [batch, seq_len]
            use_compression: 是否使用KV压缩

        Returns:
            输出张量 [batch, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape

        # Q计算(也压缩到相同维度以便与K匹配)
        q = self.q_proj(x)  # [batch, seq_len, compress_dim]

        # Q重塑为多头格式
        q = q.view(batch_size, seq_len, self.n_heads, self.compress_per_head).transpose(
            1, 2)  # [batch, heads, seq_len, compress_per_head]

        # K和V计算和压缩
        kv = self.kv_proj(x)  # [batch, seq_len, compress_dim * 2]
        k_compressed, v_compressed = kv.chunk(
            2, dim=-1)  # [batch, seq_len, compress_dim]

        # K和V重塑为多头格式
        k = k_compressed.view(batch_size, seq_len, self.n_heads,
                              self.compress_per_head).transpose(1, 2)
        v = v_compressed.view(batch_size, seq_len, self.n_heads,
                              self.compress_per_head).transpose(1, 2)

        # 应用RoPE(Q和K现在维度匹配)
        cos, sin = self.rope(seq_len, x.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 应用掩码
        if mask is not None:
            attn_scores = attn_scores.masked_fill(
                mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # Softmax
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # 应用注意力到V
        # [batch, heads, seq_len, compress_per_head]
        attn_output = torch.matmul(attn_probs, v)

        # 重塑回原始格式
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.compress_dim)

        # 输出投影恢复到d_model
        output = self.o_proj(attn_output)

        return output


class EnhancedCognitiveAttentionLightweight(nn.Module):
    """
    轻量版增强认知注意力
    仅使用RoPE,不使用KV压缩
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 2048,
        dropout: float = 0.1
    ):
        """
        初始化轻量版增强认知注意力

        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            max_seq_len: 最大序列长度
            dropout: Dropout概率
        """
        super().__init__()

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len

        # RoPE位置编码
        self.rope = RotaryPositionEmbedding(self.head_dim, max_seq_len)

        # QKV投影
        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        # 输出投影
        self.o_proj = nn.Linear(d_model, d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 缩放因子
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 [batch, seq_len, d_model]
            mask: 注意力掩码 [batch, seq_len]

        Returns:
            输出张量 [batch, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape

        # QKV计算
        qkv = self.qkv_proj(x)  # [batch, seq_len, d_model * 3]
        q, k, v = qkv.chunk(3, dim=-1)

        # 重塑为多头格式
        q = q.view(batch_size, seq_len, self.n_heads,
                   self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads,
                   self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads,
                   self.head_dim).transpose(1, 2)

        # 应用RoPE
        cos, sin = self.rope(seq_len, x.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 应用掩码
        if mask is not None:
            attn_scores = attn_scores.masked_fill(
                mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # Softmax
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # 应用注意力到V
        attn_output = torch.matmul(attn_probs, v)

        # 重塑回原始格式
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        # 输出投影
        output = self.o_proj(attn_output)

        return output


def create_enhanced_attention(
    d_model: int,
    n_heads: int,
    compress_ratio: int = 4,
    max_seq_len: int = 2048,
    use_compression: bool = True,
    dropout: float = 0.1
) -> nn.Module:
    """
    创建增强注意力模块

    Args:
        d_model: 模型维度
        n_heads: 注意力头数
        compress_ratio: KV压缩比例
        max_seq_len: 最大序列长度
        use_compression: 是否使用KV压缩
        dropout: Dropout概率

    Returns:
        增强注意力模块
    """
    if use_compression:
        return EnhancedCognitiveAttention(
            d_model=d_model,
            n_heads=n_heads,
            compress_ratio=compress_ratio,
            max_seq_len=max_seq_len,
            dropout=dropout
        )
    else:
        return EnhancedCognitiveAttentionLightweight(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout
        )
