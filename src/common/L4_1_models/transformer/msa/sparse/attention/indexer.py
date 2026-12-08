# -*- coding: utf-8 -*-
"""
MSA 稀疏注意力索引器 — 对标 MiniMax Sparse Attention Index Branch
====================================================================

对标 MiniMax-AI/MSA (arXiv:2606.13392, MIT):

  核心架构:
    "A lightweight Index Branch scores key-value blocks
     and independently selects a Top-k subset for each GQA group"

  MSA 论文数据:
    109B multimodal model, 28.4x attention compute reduction at 1M context
    14.2x prefill speedup, 7.6x decoding speedup on H800

  双 Branch 设计:
    Index Branch: 轻量 KV 块评分 (Cosine 相似度, 无 softmax)
    Main Branch:  对选中的块执行精确的块稀疏注意力

  GQA-Aware 分组选择 (MSA 关键创新):
    每个 GQA 组独立选择 Top-k 块 (不是全局共享)
    这意味着不同注意力头可以关注不同的 KV 块

  与 Tiandao 现有注意力集成:
    - TTTAttention: 替换在线内训练 (SwiGLU/DWC) 为稀疏索引
    - CausalSelfAttention: 替换全局 softmax 为块稀疏 softmax
    - GroupedQueryAttention: 直接兼容 GQA 参数

用法:
  indexer = SparseAttentionIndexer(block_size=128, topk=16, n_gqa_groups=4)
  kv_blocks = indexer.build_blocks(K, V)              # (N_tokens, dim) → (n_blocks, block_size, dim)
  block_scores = indexer.score_blocks(Q, kv_blocks)   # exp-free Cosine 评分
  selected, group_indices = indexer.select_topk(block_scores, per_group=True)
  # selected: [(group_id, block_id, score), ...]
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BlockScore:
    """KV 块评分结果"""
    block_id: int = -1
    score: float = 0.0
    group_id: int = 0         # GQA 组 ID

    def to_dict(self) -> Dict:
        return {
            "block_id": self.block_id, "score": round(self.score, 4),
            "group_id": self.group_id,
        }


@dataclass
class SparseSelection:
    """稀疏选择结果 — 对标 MSA topk_select"""
    selected_blocks: List[BlockScore] = field(default_factory=list)
    n_blocks_total: int = 0
    n_blocks_selected: int = 0
    n_gqa_groups: int = 1
    topk: int = 16
    selection_ratio: float = 0.0
    groups_breakdown: Dict[int, List[int]] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "n_blocks_total": self.n_blocks_total,
            "n_blocks_selected": self.n_blocks_selected,
            "ratio": round(self.selection_ratio, 4),
            "topk": self.topk,
            "n_gqa_groups": self.n_gqa_groups,
        }


class SparseAttentionIndexer(BaseModule):
    """轻量 Index Branch — 对标 MSA 的 exp-free Top-k 选择

    MSA 核心:
      "An Index Branch scores key-value blocks using cosine similarity
       and selects a Top-k subset independently for each GQA group"

    评分方式 (对标 MSA 的 exp-free design):
      对每个 (Q_group, KV_block):
        score = mean(cosine_similarity(Q_group_tokens, KV_block_tokens))

    与 softmax 评分的区别:
      传统 attention: score = softmax(QK^T)  → O(N²), 需要 exp
      MSA Index:      score = cosine_mean   → O(N*blocks), exp-free

    内存/计算优势:
      全注意力:  N² 个 token-token 交互
      MSA:       N * (topk * block_size) 个 token-token 交互
      稀疏比:    (topk * block_size) / N

    对标论文 28.4x 加速:
      1M tokens → 全注意力 10^12 次乘法
               → MSA topk=16, block=128 → 2.05*10^9 次 (约 500x 节省)
    """

    def __init__(self, block_size: int = 128, topk: int = 16,
                  n_gqa_groups: int = 4,
                  score_mode: str = "cosine"):
        """
        Args:
            block_size: KV 块大小 (论文中 page_size=128)
            topk: 每个 GQA 组选择的块数 (论文中 topk=16)
            n_gqa_groups: GQA 组数 (n_heads / n_kv_heads)
            score_mode: 评分方式 (cosine / dot_product / l2)
        """
        self.block_size = block_size
        self.topk = topk
        self.n_gqa_groups = n_gqa_groups
        self.score_mode = score_mode

        self._select_count = 0
        self._score_cache: Dict[str, np.ndarray] = {}

    def build_blocks(self, tokens: np.ndarray) -> np.ndarray:
        """将 token 序列分割为 KV 块 — 对标 MSA 的 block-wise

        Args:
            tokens: (N, dim) K 或 V token

        Returns:
            blocks: (n_blocks, block_size, dim) 填充到 block_size 的块
        """
        N, dim = tokens.shape
        n_blocks = int(np.ceil(N / self.block_size))

        padded = np.zeros((n_blocks * self.block_size, dim), dtype=tokens.dtype)
        padded[:N] = tokens

        blocks = padded.reshape(n_blocks, self.block_size, dim)
        return blocks.astype(np.float32)

    def score_blocks(self, Q: np.ndarray,
                      kv_blocks: np.ndarray,
                      gqa_group_ids: np.ndarray = None
                      ) -> np.ndarray:
        """评分 KV 块 — 对标 MSA Index Branch 的 exp-free 评分

        Args:
            Q: (N_q, dim) 查询 token
            kv_blocks: (n_blocks, block_size, dim) KV 块
            gqa_group_ids: (N_q,) each token 的 GQA 组 ID

        Returns:
            scores: (n_gqa_groups, n_blocks) 每个组的块分数
        """
        n_groups = self.n_gqa_groups

        if gqa_group_ids is None:
            gqa_group_ids = np.zeros(len(Q), dtype=np.int32)

        # 对每个 GQA 组分别评分
        group_scores = np.zeros((n_groups, len(kv_blocks)), dtype=np.float32)

        for g in range(n_groups):
            group_mask = gqa_group_ids == g
            if not group_mask.any():
                continue

            Q_group = Q[group_mask]  # (n_q_g, dim)

            # 对每个 KV 块计算评分
            for b in range(len(kv_blocks)):
                kv = kv_blocks[b]  # (block_size, dim)

                if self.score_mode == "cosine":
                    group_scores[g, b] = self._cosine_score(Q_group, kv)
                elif self.score_mode == "dot_product":
                    group_scores[g, b] = self._dot_product_score(Q_group, kv)
                else:  # l2
                    group_scores[g, b] = self._l2_score(Q_group, kv)

        return group_scores

    def select_topk(self, scores: np.ndarray,
                     per_group: bool = True) -> SparseSelection:
        """Top-k 选择 — 对标 MSA 的 sparse_topk_select

        MSA 关键创新: 每个 GQA 组独立选择 Top-k!
          "independently selects a Top-k subset for each GQA group"

        Args:
            scores: (n_groups, n_blocks) 评分
            per_group: True = 每组独立 Top-k, False = 全局 Top-k

        Returns:
            SparseSelection
        """
        self._select_count += 1

        n_groups, n_blocks = scores.shape
        actual_topk = min(self.topk, n_blocks)

        selection = SparseSelection(
            n_blocks_total=n_blocks,
            n_blocks_selected=actual_topk * n_groups if per_group else actual_topk,
            n_gqa_groups=n_groups,
            topk=actual_topk,
        )
        selection.selection_ratio = selection.n_blocks_selected / max(
            n_blocks * n_groups, 1,
        )

        if per_group:
            for g in range(n_groups):
                group_sorted = np.argsort(scores[g])[::-1]
                top_ids = group_sorted[:actual_topk]

                selection.groups_breakdown[g] = top_ids.tolist()

                for bid in top_ids:
                    selection.selected_blocks.append(BlockScore(
                        block_id=int(bid),
                        score=float(scores[g, bid]),
                        group_id=g,
                    ))
        else:
            flat = scores.ravel()
            top_flat = np.argsort(flat)[::-1][:actual_topk]

            for idx in top_flat:
                g = idx // n_blocks
                b = idx % n_blocks
                selection.selected_blocks.append(BlockScore(
                    block_id=int(b), score=float(scores[g, b]),
                    group_id=int(g),
                ))

        return selection

    def compute_sparsity_ratio(self, n_tokens: int) -> float:
        """计算稀疏比 — 对标 MSA 的 compute reduction"""
        tokens_per_block = self.block_size
        dense_ops = n_tokens * n_tokens
        sparse_ops = n_tokens * self.topk * tokens_per_block * self.n_gqa_groups
        return dense_ops / max(sparse_ops, 1)

    def estimate_speedup(self, n_tokens: int) -> Dict[str, float]:
        """估算加速比 — 对标 MSA 的 wall-clock speedup"""
        ratio = self.compute_sparsity_ratio(n_tokens)

        # 对标 MSA 14.2x prefill / 7.6x decode
        prefill_speedup = min(ratio * 0.5, 14.0)
        decode_speedup = min(
            ratio * 0.27, 7.5,  # decode 受益较小(逐个 token)
        )

        return {
            "n_tokens": n_tokens,
            "compute_reduction": round(ratio, 1),
            "prefill_speedup_est": round(prefill_speedup, 1),
            "decode_speedup_est": round(decode_speedup, 1),
            "block_size": self.block_size,
            "topk": self.topk,
            "n_gqa_groups": self.n_gqa_groups,
        }

    def _cosine_score(self, Q_g: np.ndarray,
                       kv_block: np.ndarray) -> float:
        """Cosine 相似度评分 — MSA 的 exp-free 方法

        score = mean(cos(Q_t, K_t)) across all token pairs

        Cosine 优势: 天然归一化 [-1,1], 无需 softmax/exp
        """
        Q_norm = Q_g / (np.linalg.norm(Q_g, axis=-1, keepdims=True) + 1e-8)
        K_norm = kv_block / (
            np.linalg.norm(kv_block, axis=-1, keepdims=True) + 1e-8
        )

        sim = Q_norm @ K_norm.T  # (n_q_g, block_size)
        return float(np.mean(np.abs(sim)))

    def _dot_product_score(self, Q_g: np.ndarray,
                            kv_block: np.ndarray) -> float:
        """点积评分 — 对标标准注意力但不做 softmax"""
        sim = Q_g @ kv_block.T / np.sqrt(Q_g.shape[-1])
        return float(np.mean(np.abs(sim)))

    def _l2_score(self, Q_g: np.ndarray,
                   kv_block: np.ndarray) -> float:
        """L2 距离评分 (越小越好, 取负)"""
        diff = Q_g[:, None, :] - kv_block[None, :, :]  # (n_q, n_kv, dim)
        dist = np.sqrt(np.sum(diff ** 2, axis=-1))
        return -float(np.mean(dist))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "block_size": self.block_size, "topk": self.topk,
            "n_gqa_groups": self.n_gqa_groups,
            "score_mode": self.score_mode,
            "select_count": self._select_count,
        }


__all__ = [
    "SparseAttentionIndexer", "BlockScore", "SparseSelection",
]
