# -*- coding: utf-8 -*-
r"""天道稀疏3D嵌入引擎 — 类型定义

TRELLIS.2 (MIT License, Microsoft) 核心可迁移设计模式:

1. Sparse VarLen Attention (可变长度稀疏注意力)
   - VarLenTensor: (feats, coords, layout) 三要素
   - Tiandao: SparseVarLenAttention — 变长认知状态的自适应注意力

2. adaLN-Zero + Shared Modulation (共享条件调制)
   - 6参数调制: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
   - share_mod: 所有DiT块共享modulation参数 → 显存削减90%
   - Zero初始化: 训练开始时gate=0 → 恒等映射 → 稳定训练
   - Tiandao: AdaLNZeroModulator — 认知块的条件调制

3. Multi-Resolution Cascade (多分辨率级联生成)
   - 三阶段: 粗结构(512³) → 细节(1024³) → 纹理(1536³)
   - Tiandao: MultiResCascadePipeline — 认知输出的渐进细化

4. Dense → Sparse 转换 (密集→稀疏流转换)
   - Stage1: 密集DiT在16³/32³网格上
   - Stage2+: 稀疏DiT仅作用于有物体的体素
   - Tiandao: Dense2SparseBridge — 认知的渐进式注意力稀疏化

5. S2C/C2S 空间-通道转换 (Spatial2Channel)
   - 下采样: 空间信息无损压缩到通道维度
   - 上采样: 通道信息解压到空间维度
   - Tiandao: SpatialChannelTransposer — 认知状态的空间-通道变换
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class VarLenTensor:
    """TRELLIS.2 VarLenTensor — 变长序列张量

    TRELLIS.2 核心:
      - feats: (N, C) 特征矩阵 (N=总元素数, C=通道数)
      - lengths: (B,) 每个batch的长度
      - cumsum: 累积和, 用于索引 → [0, n1, n1+n2, ...]
      - layout: "varlen" 固定

    操作:
      - slice: 按cumsum边界裁切
      - gather: 按索引汇聚
      - broadcast: 广播到每个batch元素
      - reduce: sum/mean per batch

    Tiandao 适配:
      认知状态的变长序列 — 不同batch有不同的认知状态长度
      (example: batch[0]有3个并行模块, batch[1]有5个)
    """

    def __init__(self, features: np.ndarray, lengths: List[int]):
        self.feats = features.astype(np.float32)
        self.lengths = np.array(lengths, dtype=np.int64)
        self.cumsum = np.cumsum(np.concatenate([[0], self.lengths]))
        self.layout = "varlen"

    @property
    def batch_size(self) -> int:
        return len(self.lengths)

    @property
    def total_elements(self) -> int:
        return self.feats.shape[0]

    @property
    def channels(self) -> int:
        return self.feats.shape[1]

    def to_dense(self, pad_value: float = 0.0) -> np.ndarray:
        """TRELLIS.2: 变长→密集 (pad到max_len)"""
        max_len = int(self.lengths.max())
        dense = np.full((self.batch_size, max_len, self.channels),
                         pad_value, dtype=np.float32)
        for b in range(self.batch_size):
            s = int(self.cumsum[b])
            e = int(self.cumsum[b + 1])
            dense[b, :self.lengths[b]] = self.feats[s:e]
        return dense

    @classmethod
    def from_dense(cls, dense: np.ndarray, mask: np.ndarray = None) -> 'VarLenTensor':
        """密集→变长"""
        B, T, C = dense.shape
        if mask is None:
            mask = np.any(dense != 0, axis=-1)
        lengths = mask.sum(axis=-1).astype(np.int64)
        feats_list = []
        for b in range(B):
            indices = np.where(mask[b])[0]
            feats_list.append(dense[b, indices])
        return cls(np.concatenate(feats_list, axis=0), lengths.tolist())

    def pool(self, mode: str = "mean") -> np.ndarray:
        """TRELLIS.2: 变长→固定长度 (pooling)

        reduce: sum/mean每个batch → (B, C)
        """
        result = np.zeros((self.batch_size, self.channels), dtype=np.float32)
        for b in range(self.batch_size):
            s = int(self.cumsum[b])
            e = int(self.cumsum[b + 1])
            if s < e:
                if mode == "mean":
                    result[b] = self.feats[s:e].mean(axis=0)
                else:
                    result[b] = self.feats[s:e].sum(axis=0)
        return result

    def __repr__(self):
        return (f"VarLenTensor(B={self.batch_size}, "
                f"N={self.total_elements}, C={self.channels}, "
                f"len={self.lengths.tolist()})")


__all__ = ["VarLenTensor"]
