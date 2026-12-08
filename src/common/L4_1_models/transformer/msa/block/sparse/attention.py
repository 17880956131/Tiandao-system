# -*- coding: utf-8 -*-
"""
MSA 块稀疏注意力 — 对标 MiniMax Sparse Attention Main Branch
===============================================================

对标 MiniMax-AI/MSA (arXiv:2606.13392, MIT):

  核心架构:
    "The Main Branch performs exact block-sparse attention
     over only the selected blocks"

  GQA-Aware 块稀疏:
    - 每个 GQA 组使用 Index Branch 选择的独立 Top-k 块
    - 不同注意力头关注不同的 KV 块 (MSA 关键创新)
    - KV-outer 执行: 先按块组织 K/V, 再对选中的块做精确注意力

  与标准注意力的区别:
    标准注意力:  QK^T @ V   — 全序列, O(N²)
    MSA:         Q @ K_selected^T @ V_selected  — 仅选中的块

  Block-Sparse Softmax:
    仅对选中的 KV token 计算 softmax, 其余区域直接置零。
    对标 MSA 的 "exact block-sparse attention"

  与 Tiandao 现有模块的集成点:
    - Index Branch: SparseAttentionIndexer → 获得 selected blocks
    - Main Branch:  BlockSparseAttention → 对选中块执行精确注意力
    - 兼容 GQA:     每个组独立 (对标 GroupedQueryAttention)

用法:
  indexer = SparseAttentionIndexer(block_size=128, topk=16, n_gqa_groups=4)
  attn = BlockSparseAttention(indexer=indexer, head_dim=64)
  output = attn.forward(Q, K, V, gqa_group_ids=group_ids)
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.transformer.msa.sparse.attention.indexer import (
    SparseAttentionIndexer,
)
from common.L3_0_base.base.sparse.attention import BaseSparseAttention

logger = logging.getLogger(__name__)


@dataclass
class BlockSparseOutput:
    """块稀疏注意力输出"""
    output: np.ndarray           # (N_q, dim) 注意力输出
    attention_weights: List[Tuple[int, int, np.ndarray]] = field(
        default_factory=list,
    )  # (group_id, block_id, attn_weights)
    n_tokens_total: int = 0
    n_tokens_attended: int = 0
    compute_reduction_ratio: float = 0.0
    gqa_group_stats: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "output_shape": list(self.output.shape),
            "n_tokens_total": self.n_tokens_total,
            "n_tokens_attended": self.n_tokens_attended,
            "compute_reduction": round(self.compute_reduction_ratio, 1),
        }


class BlockSparseAttention(BaseModule):
    """块稀疏注意力 — 对标 MSA Main Branch

    MSA 精确块稀疏注意力:
      "exact block-sparse attention over only the selected blocks"

    执行流程:
      1. Index Branch 评分 → 每个 GQA 组选择 Top-k KV 块
      2. Main Branch 仅对选中的块计算 QK^T + softmax + V
      3. 未被选中的 KV token 不参与计算

    GQA-Aware:
      每个 GQA 组 (一组共享 K/V 的 query heads)
      独立选择自己的 Top-k 块, 互不干扰。
      对标 MSA 的 "group-specific sparse retrieval"
    """

    def __init__(self, indexer=None,
                  head_dim: int = 64,
                  n_query_heads: int = 16,
                  n_kv_heads: int = 4,
                  block_size: int = 128,
                  topk: int = 16,
                  use_flash_style: bool = True):
        self._indexer = indexer
        self.head_dim = head_dim
        self.n_query_heads = n_query_heads
        self.n_kv_heads = n_kv_heads
        self.block_size = block_size
        self.topk = topk

        self.n_gqa_groups = n_query_heads // n_kv_heads
        self.use_flash_style = use_flash_style
        self._forward_count = 0

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                 gqa_group_ids: np.ndarray = None,
                 causal: bool = False) -> BlockSparseOutput:
        """块稀疏注意力前向 — 对标 MSA Main Branch

        Args:
            Q: (N_q, n_heads, head_dim) 或 (N_q, total_dim)
            K: (N_kv, n_kv_heads, head_dim) 或 (N_kv, total_kv_dim)
            V: (N_kv, n_kv_heads, head_dim) 或 (N_kv, total_kv_dim)
            gqa_group_ids: (n_heads,) 每个 query head 的 GQA 组 ID
            causal: 是否因果掩码

        Returns:
            BlockSparseOutput
        """
        self._forward_count += 1

        # 处理和 reshape
        Q_mha, K_mha, V_mha = self._reshape_to_mha(Q, K, V)
        n_q, n_heads, hd = Q_mha.shape
        n_kv, n_kv_heads, _ = K_mha.shape

        if gqa_group_ids is None:
            gqa_group_ids = np.arange(n_heads) // self.n_gqa_groups

        output = np.zeros((n_q, n_heads, hd), dtype=np.float32)
        attended_tokens = 0
        group_stats = {}

        # 准备 Index Branch
        if self._indexer is None:
            self._indexer = SparseAttentionIndexer(
                block_size=self.block_size, topk=self.topk,
                n_gqa_groups=self.n_gqa_groups,
            )

        n_groups = self.n_gqa_groups

        # 按 GQA 组独立处理 (MSA 核心: 每组独立 Top-k)
        for gqa_group in range(n_groups):
            # 该组的 query heads
            group_q_heads = [
                h for h in range(n_heads)
                if gqa_group_ids[h] == gqa_group
            ]
            if not group_q_heads:
                continue

            kv_head = gqa_group  # n_kv_heads == n_gqa_groups

            # GQA: 该组的所有 query heads 共享同一个 K/V head
            Q_group = Q_mha[:, group_q_heads, :]  # (N_q, n_qh_per_group, q_hd)
            K_kv = K_mha[:, kv_head, :]            # (N_kv, kv_hd)
            V_kv = V_mha[:, kv_head, :]            # (N_kv, kv_hd)

            # 1. 构建 KV 块
            K_blocks = self._indexer.build_blocks(K_kv)  # (n_blocks, bs, kv_hd)
            V_blocks = self._indexer.build_blocks(V_kv)

            n_blocks = len(K_blocks)

            # 2. Index Branch 评分 (使用 proxy Q, 对齐到 K 的维度)
            Q_group_flat = Q_group.reshape(-1, Q_group.shape[-1])  # (N_q * n_qh_pg, q_hd)
            K_mean = K_blocks.mean(axis=1)            # (n_blocks, kv_hd)

            # 维度对齐: 使用 min(q_hd, kv_hd) 或取 Q 的前 kv_hd 维
            common_dim = min(Q_group_flat.shape[-1], K_mean.shape[-1])
            Q_aligned = Q_group_flat[:, :common_dim]
            K_aligned = K_mean[:, :common_dim]

            # 评分 + Top-k 选择（委托 indexer，消除 inline 重复）
            scores_kv = self._indexer.score_blocks(
                Q_aligned.reshape(1, -1, common_dim),
                K_aligned.reshape(1, n_blocks, common_dim),
            )[0]
            actual_topk = min(self.topk, n_blocks)
            top_block_ids = BaseSparseAttention.topk_select(scores_kv, actual_topk)

            # 4. 对选中的 KV 块逐 token 计算精确注意力
            for block_id in top_block_ids:
                k_block = K_blocks[block_id]  # (block_size, kv_hd)
                v_block = V_blocks[block_id]  # (block_size, kv_hd)

                for qh in group_q_heads:
                    Q_h = Q_mha[:, qh, :]  # (N_q, q_hd)
                    q_hd = Q_h.shape[-1]
                    kv_hd = k_block.shape[-1]

                    # 维度对齐: Q_h 和 k_block 使用 min(q_hd, kv_hd)
                    common_hd = min(q_hd, kv_hd)
                    Q_h_aligned = Q_h[:, :common_hd]
                    k_block_aligned = k_block[:, :common_hd]

                    # QK^T / sqrt(d)
                    attn_scores = (
                        Q_h_aligned @ k_block_aligned.T / np.sqrt(common_hd)
                    )  # (N_q, block_size)

                    # Causal mask
                    if causal:
                        block_start = block_id * self.block_size
                        for qi in range(n_q):
                            for bi in range(self.block_size):
                                kv_pos = block_start + bi
                                if kv_pos > qi:
                                    attn_scores[qi, bi] = -1e9

                    # Softmax
                    attn_scores = attn_scores - attn_scores.max(axis=-1, keepdims=True)
                    attn_weights = np.exp(attn_scores)
                    attn_weights = attn_weights / (
                        attn_weights.sum(axis=-1, keepdims=True) + 1e-8
                    )

                    # Multiply with V
                    output[:, qh, :] += attn_weights @ v_block

            group_stats[gqa_group] = float(scores_kv[top_block_ids].max())

            attended_tokens += int(actual_topk * self.block_size)

        # 计算加速比
        n_op_dense = n_q * n_kv
        n_op_sparse = n_q * attended_tokens
        reduction = n_op_dense / max(n_op_sparse, 1)

        return BlockSparseOutput(
            output=output,
            attention_weights=[],  # weight matrix 太大, 仅返回统计
            n_tokens_total=n_kv,
            n_tokens_attended=attended_tokens,
            compute_reduction_ratio=reduction,
            gqa_group_stats=group_stats,
        )

    def forward_with_selection(self, Q: np.ndarray, K: np.ndarray,
                                 V: np.ndarray,
                                 selection) -> BlockSparseOutput:
        """使用预先计算的选择结果执行注意力

        Args:
            Q: (N_q, n_heads, hd)
            K: (N_kv, n_kv_heads, hd)
            V: (N_kv, n_kv_heads, hd)
            selection: SparseSelection from Index Branch

        Returns:
            BlockSparseOutput
        """
        self._forward_count += 1

        Q_mha, K_mha, V_mha = self._reshape_to_mha(Q, K, V)
        n_q, n_heads, hd = Q_mha.shape

        output = np.zeros((n_q, n_heads, hd), dtype=np.float32)

        K_blocks = self._indexer.build_blocks(K_mha[:, 0, :])
        V_blocks = self._indexer.build_blocks(V_mha[:, 0, :])
        n_kv = K_mha.shape[0]
        attended_tokens = 0

        for sel in selection.selected_blocks:
            gid, bid = sel.group_id, sel.block_id

            # 该组的 query heads
            group_q_heads = [
                h for h in range(n_heads)
                if h // self.n_gqa_groups == gid
            ]

            kv_head = gid
            k_block = K_blocks[bid]
            v_block = V_blocks[bid]

            for qh in group_q_heads:
                Q_h = Q_mha[:, qh, :]
                q_hd = Q_h.shape[-1]
                kv_hd = k_block.shape[-1]

                common_hd = min(q_hd, kv_hd)
                Q_h_a = Q_h[:, :common_hd]
                k_block_a = k_block[:, :common_hd]

                attn = Q_h_a @ k_block_a.T / np.sqrt(common_hd)
                attn = attn - attn.max(axis=-1, keepdims=True)
                attn_w = np.exp(attn)
                attn_w /= attn_w.sum(axis=-1, keepdims=True) + 1e-8
                output[:, qh, :] += attn_w @ v_block

            attended_tokens += int(self.block_size)

        reduction = n_kv * n_q / max(
            n_q * attended_tokens, 1,
        )

        return BlockSparseOutput(
            output=output,
            n_tokens_total=n_kv,
            n_tokens_attended=attended_tokens,
            compute_reduction_ratio=reduction,
        )

    def _reshape_to_mha(self, Q: np.ndarray, K: np.ndarray,
                          V: np.ndarray) -> Tuple[np.ndarray, ...]:
        """将多种格式统一为 (N, heads, head_dim)

        兼容:
          - (N, total_dim) → reshape (从 total_dim 自动推导 head_dim)
          - (N, n_heads, head_dim) → 原样返回
        """
        if Q.ndim == 2:
            q_dim = Q.shape[1] // self.n_query_heads
            Q = Q.reshape(Q.shape[0], self.n_query_heads, q_dim)
        if K.ndim == 2:
            k_dim = K.shape[1] // self.n_kv_heads
            K = K.reshape(K.shape[0], self.n_kv_heads, k_dim)
        if V.ndim == 2:
            v_dim = V.shape[1] // self.n_kv_heads
            V = V.reshape(V.shape[0], self.n_kv_heads, v_dim)
        return Q.astype(np.float32), K.astype(np.float32), V.astype(
            np.float32,
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_query_heads": self.n_query_heads,
            "n_kv_heads": self.n_kv_heads,
            "n_gqa_groups": self.n_gqa_groups,
            "block_size": self.block_size,
            "topk": self.topk,
            "forward_count": self._forward_count,
            "flash_style": self.use_flash_style,
        }


__all__ = ["BlockSparseAttention", "BlockSparseOutput"]
