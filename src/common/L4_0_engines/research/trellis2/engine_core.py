# -*- coding: utf-8 -*-
r"""天道稀疏3D嵌入引擎 — 核心引擎逻辑

包含:
  - SparseVarLenAttention: 变长序列上的稀疏全注意力
  - AdaLNZeroModulator: adaLN-Zero 条件调制
  - SpatialChannelTransposer: 空间-通道转换
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import math
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.trellis2.engine_types import VarLenTensor


class SparseVarLenAttention(BaseModule):
    """TRELLIS.2 Sparse Full Attention — 变长序列上的稀疏全注意力

    TRELLIS.2 核心:
      - 后端可切换: flash_attn / flash_attn_3 / xformers
      - 通过 cumsum 边界实现变长序列的稀疏全注意力
      - 每batch元素独立做 self-attention (不跨batch)
      - QK RMS Norm + RoPE

    Tiandao 适配:
      多认知模块的并行注意力 — 每个模块有不同长度的上下文
    """

    def __init__(self, head_dim: int = 64, num_heads: int = 8,
                 qk_norm: bool = True):
        self._head_dim = head_dim
        self._num_heads = num_heads
        self._qk_norm = qk_norm

    def forward(self, vlt: VarLenTensor,
                q_proj: np.ndarray = None,
                k_proj: np.ndarray = None,
                v_proj: np.ndarray = None,
                o_proj: np.ndarray = None) -> VarLenTensor:
        """TRELLIS.2 变长稀疏全注意力

        Args:
            vlt: VarLenTensor (N, C) 变长特征
            q_proj: (C, H*d) Q投影
            k_proj: (C, H*d) K投影
            v_proj: (C, H*d) V投影
            o_proj: (H*d, C) O投影

        Returns: VarLenTensor (N, C) 注意力输出

        TRELLIS.2 实现:
          x → QKV投影 → 按cumsum切分 → 每batch独立flash_attn → 拼接
        """
        N, C = vlt.feats.shape
        H, d = self._num_heads, self._head_dim
        inner_dim = H * d

        # 投影 (简化: 使用随机权重如果未提供)
        if q_proj is None:
            rng = np.random.RandomState(42)
            q_proj = rng.randn(C, inner_dim).astype(np.float32) * 0.02
            k_proj = rng.randn(C, inner_dim).astype(np.float32) * 0.02
            v_proj = rng.randn(C, inner_dim).astype(np.float32) * 0.02
            o_proj = rng.randn(inner_dim, C).astype(np.float32) * 0.02

        Q = (vlt.feats @ q_proj).reshape(N, H, d)
        K = (vlt.feats @ k_proj).reshape(N, H, d)
        V = (vlt.feats @ v_proj).reshape(N, H, d)

        # QK RMS Norm (TRELLIS.2 默认)
        if self._qk_norm:
            Q = self._rms_norm(Q)
            K = self._rms_norm(K)

        # 每batch独立做注意力
        out_feats = np.zeros((N, H, d), dtype=np.float32)

        for b in range(vlt.batch_size):
            s = int(vlt.cumsum[b])
            e = int(vlt.cumsum[b + 1])
            if s >= e:
                continue

            qb = Q[s:e]
            kb = K[s:e]
            vb = V[s:e]

            # 注意力: O = softmax(QK^T/d) · V
            scale = 1.0 / math.sqrt(d)

            # 完整版 (如果len小)
            qb_t = qb.transpose(1, 0, 2)
            kb_t = kb.transpose(1, 0, 2)
            vb_t = vb.transpose(1, 0, 2)

            qkt = qb_t @ kb_t.transpose(0, 2, 1) * scale
            attn_weights = self._softmax(qkt, axis=-1)
            out = attn_weights @ vb_t
            out_feats[s:e] = out.transpose(1, 0, 2)

        # 输出投影
        out_flat = out_feats.reshape(N, inner_dim) @ o_proj

        return VarLenTensor(out_flat, vlt.lengths.tolist())

    def cross_attention(self, q_vlt: VarLenTensor,
                        kv_vlt: VarLenTensor,
                        q_proj: np.ndarray = None,
                        k_proj: np.ndarray = None,
                        v_proj: np.ndarray = None,
                        o_proj: np.ndarray = None) -> VarLenTensor:
        """TRELLIS.2 交叉注意力 — Q来自一组, K/V来自另一组"""
        N_q, C = q_vlt.feats.shape
        H, d = self._num_heads, self._head_dim
        inner_dim = H * d

        rng = np.random.RandomState(42)
        q_proj = q_proj or rng.randn(C, inner_dim).astype(np.float32) * 0.02
        k_proj = k_proj or rng.randn(C, inner_dim).astype(np.float32) * 0.02
        v_proj = v_proj or rng.randn(C, inner_dim).astype(np.float32) * 0.02
        o_proj = o_proj or rng.randn(inner_dim, C).astype(np.float32) * 0.02

        Q = (q_vlt.feats @ q_proj).reshape(N_q, H, d)
        K = (kv_vlt.feats @ k_proj).reshape(kv_vlt.total_elements, H, d)
        V = (kv_vlt.feats @ v_proj).reshape(kv_vlt.total_elements, H, d)

        if self._qk_norm:
            Q = self._rms_norm(Q)
            K = self._rms_norm(K)

        scale = 1.0 / math.sqrt(d)
        out_feats = np.zeros((N_q, H, d), dtype=np.float32)

        for b in range(q_vlt.batch_size):
            qs, qe = int(q_vlt.cumsum[b]), int(q_vlt.cumsum[b + 1])
            ks, ke = int(kv_vlt.cumsum[b]), int(kv_vlt.cumsum[b + 1])
            if qs >= qe or ks >= ke:
                continue

            # cross: Q[batch] attend to KV[batch]
            qb = Q[qs:qe].transpose(1, 0, 2)
            kb = K[ks:ke].transpose(1, 0, 2)
            vb = V[ks:ke].transpose(1, 0, 2)

            qkt = qb @ kb.transpose(0, 2, 1) * scale
            attn_weights = self._softmax(qkt, axis=-1)
            out = attn_weights @ vb
            out_feats[qs:qe] = out.transpose(1, 0, 2)

        out_flat = out_feats.reshape(N_q, inner_dim) @ o_proj
        return VarLenTensor(out_flat, q_vlt.lengths.tolist())

    @staticmethod
    def _rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + eps
        return x / rms

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e / (e.sum(axis=axis, keepdims=True) + 1e-10)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "head_dim": self._head_dim,
            "num_heads": self._num_heads,
            "qk_norm": self._qk_norm,
            "attention": "VarLen Sparse Full Attention (TRELLIS.2 style)",
        }


class AdaLNZeroModulator(BaseModule):
    """TRELLIS.2 adaLN-Zero + ShareMod — 零初始化条件调制

    TRELLIS.2 核心:
      - 每个Transformer块有6个调制参数:
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
      - share_mod: 所有块共享同一个调制表 → 显存削减90%
      - Zero初始化: gate初始化为0 → 恒等映射 → 稳定训练起步

    调制公式:
      x = RMSNorm(x) * (1 + scale(t)) + shift(t)
      x = x + gate(t) * attention(x)
      x = RMSNorm(x) * (1 + scale(t)) + shift(t)
      x = x + gate(t) * ffn(x)

    Tiandao 适配:
      认知块的条件调制 — 时间步/状态控制每层的行为
    """

    def __init__(self, dim: int, num_blocks: int = 30,
                 share_mod: bool = True,
                 time_dim: int = 256,
                 condition_dim: int = 1024):
        self._dim = dim
        self._num_blocks = num_blocks
        self._share_mod = share_mod
        self._time_dim = time_dim
        self._cond_dim = condition_dim

        rng = np.random.RandomState(42)

        # TRELLIS.2: 共享调制表 → 每个块6个参数
        n_mod_tables = 1 if share_mod else num_blocks
        self._mod_table = rng.randn(n_mod_tables, 6, dim).astype(np.float32) * 0.01

        # TRELLIS.2 Zero初始化: gate权重初始化为0
        self._mod_table[:, 2, :] = 0.0
        self._mod_table[:, 5, :] = 0.0

        # 条件投影 (timestep + condition → 调制向量)
        self._time_mlp = rng.randn(time_dim, dim).astype(np.float32) * 0.02
        self._cond_mlp = rng.randn(condition_dim, dim).astype(np.float32) * 0.01

        self._mod_history: deque = deque(maxlen=50)

    def modulate(self, block_idx: int,
                 time_emb: np.ndarray,
                 cond_emb: np.ndarray = None) -> Tuple[np.ndarray, ...]:
        """TRELLIS.2 生成调制参数

        Args:
            block_idx: Transformer块索引 (0..num_blocks-1)
            time_emb: (time_dim,) 时间嵌入
            cond_emb: (cond_dim,) 条件嵌入 (图像/文本特征)

        Returns:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
            每个都是 (dim,) 向量
        """
        table_idx = 0 if self._share_mod else min(block_idx, self._num_blocks - 1)

        # 基础调制 (从表)
        base_mod = self._mod_table[table_idx]

        # TRELLIS.2 adaLN-Zero: 时间嵌入 → MLP → 调制向量
        time_signal = (time_emb @ self._time_mlp) * 0.1

        # 条件注入
        if cond_emb is not None:
            cond_signal = (cond_emb[:self._cond_dim] @ self._cond_mlp) * 0.1
        else:
            cond_signal = np.zeros(self._dim, dtype=np.float32)

        # 最终调制: base + time + cond
        shift_msa = base_mod[0] + time_signal * 0.5 + cond_signal * 0.3
        scale_msa = base_mod[1] + time_signal * 0.3 + cond_signal * 0.1
        gate_msa = base_mod[2] + time_signal * 0.1

        shift_mlp = base_mod[3] + time_signal * 0.5 + cond_signal * 0.3
        scale_mlp = base_mod[4] + time_signal * 0.3 + cond_signal * 0.1
        gate_mlp = base_mod[5] + time_signal * 0.1

        # gate 通过 sigmoid 限制到 (0, 1)
        gate_msa_sig = 1.0 / (1.0 + np.exp(-gate_msa))
        gate_mlp_sig = 1.0 / (1.0 + np.exp(-gate_mlp))

        return shift_msa, scale_msa, gate_msa_sig, shift_mlp, scale_mlp, gate_mlp_sig

    def timestep_embedding(self, t: float) -> np.ndarray:
        """TRELLIS.2 正弦时间嵌入"""
        half = self._time_dim // 2
        freqs = 1.0 / (10000.0 ** (np.arange(0, half, 2) / half))
        angles = t * freqs
        emb = np.zeros(self._time_dim, dtype=np.float32)
        emb[:half:2] = np.sin(angles)
        emb[1:half:2] = np.cos(angles)
        return emb

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "num_blocks": self._num_blocks,
            "share_mod": self._share_mod,
            "num_params": self._mod_table.size,
            "method": "adaLN-Zero" + (" + ShareMod" if self._share_mod else ""),
        }


class SpatialChannelTransposer(BaseModule):
    """TRELLIS.2 SparseSpatial2Channel / SparseChannel2Spatial

    TRELLIS.2 核心:
      - S2C: 空间分辨率→通道维度 (无损下采样)
        类似 PixelShuffle 的逆向操作
        空间维度/2 → 通道×8 (4x4→1x1 但channel×8)
      - C2S: 通道→空间分辨率 (无损上采样)

    Tiandao 适配:
      认知状态的空间-通道变换 — 密集型表示↔分布式表示
    """

    def __init__(self, block_size: int = 2):
        self._block = block_size
        self._expand = block_size ** 3

    def s2c(self, spatial: np.ndarray) -> np.ndarray:
        """TRELLIS.2 S2C — 空间→通道 下采样

        Args:
            spatial: (D*B, H*B, W*B, C) 高分辨率 或 (B, D*B, H*B, W*B, C)

        Returns: (D, H, W, C*B³) 或 (B, D, H, W, C*B³) 低分辨率高通道
        """
        B = self._block
        B3 = self._expand

        if spatial.ndim == 4:
            DH, HW, WW, C = spatial.shape
            D, H, W = DH // B, HW // B, WW // B
            result = np.zeros((D, H, W, C * B3), dtype=spatial.dtype)
            for c in range(C):
                for di in range(B):
                    for hi in range(B):
                        for wi in range(B):
                            src = spatial[di::B, hi::B, wi::B, c]
                            ch = c * B3 + di * B * B + hi * B + wi
                            result[:, :, :, ch] = src[:D, :H, :W]
            return result
        else:
            BB, DH, HW, WW, C = spatial.shape
            D, H, W = DH // B, HW // B, WW // B
            result = np.zeros((BB, D, H, W, C * B3), dtype=spatial.dtype)
            for bi in range(BB):
                result[bi] = self.s2c(spatial[bi])
            return result

    def c2s(self, compact: np.ndarray) -> np.ndarray:
        """TRELLIS.2 C2S — 通道→空间 上采样"""
        B = self._block
        B3 = self._expand

        if compact.ndim == 4:
            D, H, W, CC = compact.shape
            C = CC // B3
            result = np.zeros((D * B, H * B, W * B, C), dtype=compact.dtype)
            for c in range(C):
                for di in range(B):
                    for hi in range(B):
                        for wi in range(B):
                            ch = c * B3 + di * B * B + hi * B + wi
                            result[di::B, hi::B, wi::B, c] = compact[:, :, :, ch]
            return result
        else:
            BB, D, H, W, CC = compact.shape
            C = CC // B3
            result = np.zeros((BB, D * B, H * B, W * B, C), dtype=compact.dtype)
            for bi in range(BB):
                result[bi] = self.c2s(compact[bi])
            return result

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "block_size": self._block,
            "channel_expand": self._expand,
            "method": "SparseSpatial2Channel/C2S (TRELLIS.2)",
        }


__all__ = ["SparseVarLenAttention", "AdaLNZeroModulator", "SpatialChannelTransposer"]
