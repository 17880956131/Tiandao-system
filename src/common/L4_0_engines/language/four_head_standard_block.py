# -*- coding: utf-8 -*-
"""
标准Transformer骨干块（[P418] 增量 KV cache 支持）

[P418/2026-09-30] 从 four_head_model.py 拆出（消除 CODE-LEN-001 超限）：
  - StandardTransformerBlock：RoPE + GQA + SwiGLU + RMSNorm
  - 支持 past_kv/use_cache 增量解码（推理热路径 KV 复用复用同一类）
旧导入路径 from ...four_head_model import StandardTransformerBlock 保持兼容。
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger("FourHeadStandardBlock")

# P332 MLA潜空间注意力集成
try:
    from common.L4_0_engines.language.mla_attention import MLALatentCompressor
    MLA_AVAILABLE = True
except ImportError as e:
    _logger.debug("four_head_standard_block 执行失败: %s", e)
    MLA_AVAILABLE = False


class RMSNorm(nn.Module):
    """RMS归一化（Qwen2.5使用，epsilon=1e-6）"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class StandardTransformerBlock(nn.Module):
    """标准Transformer块（RoPE + GQA + SwiGLU + RMSNorm）"""

    def __init__(self, d_model: int, n_heads: int, num_kv_heads: int, d_ff: int,
                 dropout: float = 0.1, head_dim: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_kv_heads = num_kv_heads
        # [P189] head_dim显式参数：默认d_model//n_heads（Qwen2.5）；
        # Qwen3等模型head_dim≠d_model/n_heads（如1024/16=64但实际128）
        self.head_dim = head_dim if head_dim is not None else d_model // n_heads

        self.norm1 = RMSNorm(d_model, eps=1e-6)
        self.norm2 = RMSNorm(d_model, eps=1e-6)

        # 注意力（Qwen2.5的Q/K/V有bias，O无bias）
        self.W_Q = nn.Linear(d_model, n_heads * self.head_dim, bias=True)
        self.W_K = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=True)
        self.W_V = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=True)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        # SwiGLU FFN
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # [P209 修复问题4] 可选 KV cache 保存 — 供 ContextLifecycleManager 压缩使用
        self._kv_cache = None       # (k, v) 元组, forward 后更新
        self._last_attn_weights = None  # 注意力分数, 供冗余剪枝使用
        self._save_kv_cache = False     # 是否保存 (默认关, 避免性能影响)

        # [P332] MLA潜空间注意力支持（可选）
        self._mla_compressor = None
        self._use_mla = False

        # [P424] QK-norm（Qwen3/3.5 系列，RoPE 后逐 head 归一；None=不启用，零回归）
        self.q_norm = None
        self.k_norm = None

    def enable_qk_norm(self, q_norm_weight: torch.Tensor, k_norm_weight: torch.Tensor):
        """[P424] 加载 Qwen3 系 QK-norm 权重（逐 head 归一，weight 维度 = head_dim）"""
        hd = int(q_norm_weight.shape[0])
        if hd != self.head_dim:
            raise ValueError(f"QK-norm 维度 {hd} != head_dim {self.head_dim}")
        self.q_norm = RMSNorm(hd, eps=1e-6)
        self.k_norm = RMSNorm(hd, eps=1e-6)
        with torch.no_grad():
            self.q_norm.weight.copy_(q_norm_weight.float())
            self.k_norm.weight.copy_(k_norm_weight.float())
        _logger.info('[P424] QK-norm 已启用 head_dim=%d', hd)

    def enable_mla(self, latent_dim: int = 64):
        # [P332] 启用MLA潜空间注意力
        if not MLA_AVAILABLE:
            _logger.warning('MLA不可用，跳过启用')
            return
        self._use_mla = True
        self._mla_compressor = MLALatentCompressor(
            n_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            latent_dim=latent_dim,
        )
        _logger.info('[P332] MLA已启用，latent_dim=%d', latent_dim)

    def disable_mla(self):
        # [P332] 禁用MLA
        self._use_mla = False
        self._mla_compressor = None

    def enable_kv_cache_saving(self, enable: bool = True):
        """[P209] 启用/关闭 KV cache 保存 — ContextLifecycleManager 绑定时调用"""
        self._save_kv_cache = enable

    def forward(self, x: torch.Tensor, freq_cis: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache: bool = False) -> torch.Tensor:
        """标准 Transformer 块前向（[P418] 支持增量 KV cache）

        Args:
            x: (batch, seq_len, d_model)
            freq_cis: 位置编码表（增量时按 past_len 偏移切片）
            mask: 因果掩码（增量时自动构建 [seq_len, past_len+seq_len]）
            past_kv: (k, v) 前序 KV（增量 decode 传入，None 表示全量）
            use_cache: True 时返回 (x, (k, v)) 供调用方累积缓存

        Returns:
            x 或 (x, (k_new, v_new))
        """
        batch_size, seq_len, _ = x.shape

        # 自注意力
        residual = x
        x = self.norm1(x)

        past_len = 0
        if past_kv is not None and past_kv[0] is not None:
            past_len = past_kv[0].shape[-2]

        q = self.W_Q(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_K(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_V(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # [P332] MLA潜空间压缩（L1a 活性链修复：死权重前向接线）
        # 语义按 MLALatentCompressor 设计定：压缩器为纯 Linear、无位置感知
        #（mla_attention.py demo 喂原始 randn KV，无 RoPE），故作用于未旋转的原始 KV 投影；
        # RoPE 在解压后注入——位置编码不经过低秩瓶颈，避免旋转结构被重建破坏。
        # mla_enabled=False（默认）时 _mla_compressor=None，本分支整体跳过 → 零回归。
        if self._use_mla and self._mla_compressor is not None:
            # compressor 输入形状约定 [B, S, n_kv_heads, head_dim]，
            # 当前 k/v 为 [B, n_kv_heads, S, head_dim]，需转置对齐 API。
            k_for_comp = k.transpose(1, 2)  # [B, S, Hkv, Dh]
            v_for_comp = v.transpose(1, 2)  # [B, S, Hkv, Dh]
            latent = self._mla_compressor.compress_kv(k_for_comp, v_for_comp)   # [B, S, latent_dim]
            k_rec = self._mla_compressor.decompress_k(latent)                   # [B, S, Hkv, Dh]
            v_rec = self._mla_compressor.decompress_v(latent)                   # [B, S, Hkv, Dh]
            k = k_rec.transpose(1, 2)  # [B, Hkv, S, Dh]
            v = v_rec.transpose(1, 2)  # [B, Hkv, S, Dh]

        # RoPE：增量时新 token 的位置从 past_len 开始（past KV 已按历史位置旋转）
        if past_len > 0 and freq_cis.shape[0] >= past_len + seq_len:
            q = self._apply_rope(q, freq_cis[past_len:past_len + seq_len])
            k = self._apply_rope(k, freq_cis[past_len:past_len + seq_len])
        else:
            q = self._apply_rope(q, freq_cis)
            k = self._apply_rope(k, freq_cis)

        # [P424] QK-norm（Qwen3 系：RoPE 后逐 head RMS 归一）
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # GQA：重复KV头（先 repeat 再拼 past——缓存 KV 为 repeat 后 n_heads）
        if self.num_kv_heads < self.n_heads:
            repeat = self.n_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        # 拼接前序 KV（增量 decode，head 数一致后拼接）
        if past_len > 0:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)

        # 注意力计算（增量时 mask 自动构建：新 token 可看全部 past + 自身）
        if mask is None and past_len > 0:
            mask = torch.triu(
                torch.full((seq_len, past_len + seq_len), float("-inf"),
                           device=x.device, dtype=torch.float32),
                diagonal=1 + past_len,
            )
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            if past_len > 0 and mask.shape[-1] < attn.shape[-1]:
                # mask 只覆盖新段：拼接到全长度
                pad = torch.zeros(attn.shape[-2], attn.shape[-1] - mask.shape[-1],
                                  device=mask.device, dtype=mask.dtype)
                mask = torch.cat([pad, mask], dim=-1)
            attn = attn + mask
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.out_proj(out)
        x = residual + self.dropout(out)

        # [P209 修复问题4] 保存 KV cache 和注意力权重 (如果启用)
        if self._save_kv_cache:
            self._kv_cache = (k.detach(), v.detach())
            self._last_attn_weights = attn.detach()

        # SwiGLU FFN
        residual = x
        x = self.norm2(x)
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        x = residual + self.dropout(self.down_proj(gate * up))

        if use_cache:
            # 返回新段的 KV（不含 past，由调用方拼接/累积）
            return x, (k[:, :, past_len:, :], v[:, :, past_len:, :])
        return x

    @staticmethod
    def _apply_rope(x: torch.Tensor, freq_cis: torch.Tensor) -> torch.Tensor:
        """应用RoPE位置编码"""
        seq_len = x.shape[2]
        freq_cis = freq_cis[:seq_len]  # (seq_len, head_dim/2, 2)
        cos = freq_cis[..., 0].view(1, 1, seq_len, -1)  # (1, 1, seq_len, head_dim/2)
        sin = freq_cis[..., 1].view(1, 1, seq_len, -1)
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        # 正确的RoPE: [x1*cos - x2*sin, x2*cos + x1*sin]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
