# -*- coding: utf-8 -*-
"""稀疏注意力共享基类 — 消除滑动窗口掩码/因果掩码/Top-k 选择的重复实现

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 合并自 3 处重复实现：
    1. transformer/sparse_attention.py 的 _create_sliding_window_mask / _create_causal_mask
    2. infra/runtime/runtime_accelerator.py 的 sparse_attention_mask
    3. cognitive/cognitive_attention/sparse_attention.py 的 SparseAttentionMask.generate
  - 统一为 numpy/torch 双版本工具方法
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Optional, Tuple

import logging
from common.L1_0_definitions.brand import get_logger
logger = get_logger("base_sparse_attention")


class BaseSparseAttention(BaseModule):
    """稀疏注意力共享基类 — 掩码生成 + Top-k 选择 + 加速比估算"""

    @staticmethod
    def make_sliding_window_mask(seq_len: int, window_size: int,
                                  backend: str = "torch") -> "torch.Tensor | np.ndarray":
        """生成滑动窗口掩码

        Args:
            seq_len: 序列长度
            window_size: 窗口大小（token 数）
            backend: "torch" 或 "numpy"

        Returns:
            [seq_len, seq_len] 掩码矩阵，1.0=可见 0.0=屏蔽
        """
        half = window_size // 2
        if backend == "torch":
            import torch
            mask = torch.zeros(seq_len, seq_len)
            for i in range(seq_len):
                start = max(0, i - half)
                end = min(seq_len, i + half + 1)
                mask[i, start:end] = 1.0
            return mask
        else:
            mask = np.zeros((seq_len, seq_len), dtype=np.float32)
            for i in range(seq_len):
                start = max(0, i - half)
                end = min(seq_len, i + half + 1)
                mask[i, start:end] = 1.0
            return mask

    @staticmethod
    def make_causal_mask(seq_len: int,
                          backend: str = "torch") -> "torch.Tensor | np.ndarray":
        """生成因果掩码（下三角）"""
        if backend == "torch":
            import torch
            return torch.tril(torch.ones(seq_len, seq_len))
        else:
            return np.tril(np.ones((seq_len, seq_len), dtype=np.float32))

    @staticmethod
    def topk_select(scores: np.ndarray, k: int,
                     axis: int = -1) -> np.ndarray:
        """Top-k 选择（返回索引）

        Args:
            scores: 评分矩阵
            k: 选取数量
            axis: 沿哪个轴选 top-k
        """
        if k >= scores.shape[axis]:
            return np.arange(scores.shape[axis])
        return np.argpartition(-scores, k, axis=axis)[..., :k]

    @staticmethod
    def estimate_speedup(seq_len: int, dense_len: int,
                          sparse_factor: float) -> float:
        """估算稀疏注意力相对稠密注意力的加速比

        Args:
            seq_len: 实际序列长度
            dense_len: 稠密注意力的等效序列长度
            sparse_factor: 稀疏化因子（0-1，越小越稀疏）

        Returns:
            加速比 (dense_ops / sparse_ops)
        """
        dense_ops = seq_len * dense_len
        sparse_ops = seq_len * max(1, int(dense_len * sparse_factor))
        return round(dense_ops / max(sparse_ops, 1), 2)


__all__ = ["BaseSparseAttention"]
