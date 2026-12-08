# -*- coding: utf-8 -*-
"""
MSA Tiandao 适配器 — ⚠️ 已废弃

v2.6.0 变更（规则 J：变体收敛）：
  - 全项目零引用、未在 module_registry 注册
  - 功能已被 msa_block_sparse_attention.py + msa_sparse_attention_indexer.py 覆盖
  - 保留文件供历史参考，不再维护

原功能：桥接 Tiandao 注意力到 MSA 双 Branch 稀疏管道
"""


from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.transformer.msa.block.sparse.attention import (
    BlockSparseAttention,
)
from common.L4_1_models.transformer.msa.sparse.attention.indexer import (
    SparseAttentionIndexer,
)

logger = logging.getLogger(__name__)


@dataclass
class MSAStats:
    """MSA 统计 — 对标 MSA 论文的性能数据"""
    mode: str = "ttt"             # ttt / standard / gqa
    n_tokens: int = 0
    n_blocks: int = 0
    n_selected: int = 0
    compute_reduction: float = 0.0
    prefill_speedup_est: float = 0.0
    decode_speedup_est: float = 0.0
    sparse_ratio: float = 0.0
    index_time_ms: float = 0.0
    attention_time_ms: float = 0.0
    total_time_ms: float = 0.0
    group_scores: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "mode": self.mode, "n_tokens": self.n_tokens,
            "n_blocks": self.n_blocks, "n_selected": self.n_selected,
            "compute_reduction": round(self.compute_reduction, 1),
            "prefill_speedup_est": round(self.prefill_speedup_est, 1),
            "decode_speedup_est": round(self.decode_speedup_est, 1),
            "sparse_ratio": round(self.sparse_ratio, 4),
            "time_ms": round(self.total_time_ms, 1),
        }

    def to_cognitive_injection(self) -> Dict[str, Any]:
        """转换为认知矩阵注入格式 — 对标三线验证"""
        return {
            "attention_sparsity": {
                "mode": self.mode,
                "compute_reduction": round(self.compute_reduction, 1),
                "sparse_ratio": round(self.sparse_ratio, 4),
                "n_tokens_attended": self.n_selected * self.n_tokens // max(self.n_blocks, 1),
            },
            "group_attention_scores": {
                str(k): round(v, 4) for k, v in self.group_scores.items()
            },
            "speedup_estimates": {
                "prefill": round(self.prefill_speedup_est, 1),
                "decode": round(self.decode_speedup_est, 1),
            },
        }


# ═══════════════════════════════════════════════
#  MSAAdapter
# ═══════════════════════════════════════════════

class MSAAdapter(BaseModule):
    """MSA 适配器 — 将 Tiandao 注意力桥接到 MSA 双 Branch 稀疏管道

    三种模式:
      - "ttt":     包装 TTTAttention, 替换在线内训练为稀疏索引
      - "standard": 包装 CausalSelfAttention, 替换全 softmax 为块稀疏 softmax
      - "gqa":     包装 GroupedQueryAttention, 直接兼容 GQA 参数

    对标论文:
      "Designed around a principle of simplicity and scalability,
       MSA is deliberately streamlined"
    """

    def __init__(self, mode: str = "ttt",
                  block_size: int = 128, topk: int = 16,
                  n_query_heads: int = 16, n_kv_heads: int = 4,
                  head_dim: int = 64,
                  score_mode: str = "cosine"):
        """
        Args:
            mode: 注意力模式 (ttt/standard/gqa)
            block_size: KV 块大小 (对标 MSA page_size=128)
            topk: 每 GQA 组选择的块数 (对标 MSA topk=16)
            n_query_heads: query heads 数
            n_kv_heads: KV heads 数
            head_dim: 每个 head 的维度
            score_mode: 评分方式 (cosine/dot_product)
        """
        self.mode = mode
        self.block_size = block_size
        self.topk = topk
        self.n_query_heads = n_query_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_gqa_groups = n_query_heads // n_kv_heads

        n_gqa_groups = self.n_gqa_groups

        self._indexer = SparseAttentionIndexer(
            block_size=block_size, topk=topk,
            n_gqa_groups=n_gqa_groups, score_mode=score_mode,
        )

        self._attention = BlockSparseAttention(
            indexer=self._indexer, head_dim=head_dim,
            n_query_heads=n_query_heads, n_kv_heads=n_kv_heads,
            block_size=block_size, topk=topk,
        )

        self._wrapped_attention: Any = None
        self._forward_count = 0
        self._stats_history: List[MSAStats] = []

    def wrap_attention(self, attention_layer):
        """包装 Tiandao 注意力层

        接受以下类型:
          - TTTAttention (Tiandao TTT visual)
          - CausalSelfAttention (标准 GPT 风格)
          - GroupedQueryAttention (Hermes 风格 GQA)
          - 任何有 forward() 方法的注意力层

        Args:
            attention_layer: 现有注意力层实例
        """
        self._wrapped_attention = attention_layer

        # 尝试从现有层提取参数
        if hasattr(attention_layer, "num_heads"):
            self.n_query_heads = attention_layer.num_heads
        if hasattr(attention_layer, "n_kv_heads"):
            self.n_kv_heads = attention_layer.n_kv_heads
        elif hasattr(attention_layer, "n_heads"):
            self.n_query_heads = attention_layer.n_heads

    def forward(self, x: np.ndarray,
                 K: np.ndarray = None, V: np.ndarray = None,
                 gqa_group_ids: np.ndarray = None,
                 use_sparse: bool = True,
                 return_stats: bool = True,
                 **kwargs) -> Tuple[np.ndarray, Optional[MSAStats]]:
        """MSA 前向 — 对标 MSA 的双 Branch 管道

        Args:
            x: (N, dim) 输入 token
            K: (N_kv, dim) 可选预计算 K
            V: (N_kv, dim) 可选预计算 V
            gqa_group_ids: (n_heads,) GQA 组 ID
            use_sparse: True = MSA 稀疏管道, False = 原始全注意力
            return_stats: 是否返回统计信息

        Returns:
            output, stats
        """
        import time

        self._forward_count += 1
        t0 = time.time()

        if not use_sparse:
            if self._wrapped_attention:
                output = self._wrapped_attention(x, **kwargs)
                if isinstance(output, tuple):
                    output = output[0]
            else:
                output = x
            return output, None

        # ── MSA 双 Branch 管道 ──

        N = x.shape[0] if x.ndim == 2 else x.shape[1]
        dim = x.shape[-1]

        # 1. 从原始注意力层提取 Q/K/V
        if K is None or V is None:
            if hasattr(self._wrapped_attention, "qkv_proj"):
                # 融合式 QKV 投影 (四头注意力等)
                qkv = self._wrapped_attention.qkv_proj(x)
                pass
            else:
                # 回退: 用 x 自身作为 Q/K/V
                K = x
                V = x

        if K is None:
            K = x
        if V is None:
            V = x

        t_index_start = time.time()

        # 2. Index Branch: 评分 + Top-k 选择
        n_kv_tokens = K.shape[0]
        K_blocks = self._indexer.build_blocks(K)
        n_blocks = len(K_blocks)

        # 每个 token 分配一个 GQA group (跨所有 query heads 轮询)
        # 对标 MSA: Index Branch 对每个 GQA 组独立评分
        n_tokens_q = x.shape[0] if x.ndim == 2 else x.shape[1]
        token_gqa_ids = (
            np.arange(n_tokens_q, dtype=np.int32) % self.n_gqa_groups
        )

        # Index Branch 使用 proxy Q (与 K 同维度) — 对标 MSA 的 "proxy Q slice"
        kv_head_dim = K.shape[1] // self.n_kv_heads
        proxy_q = x[:, :self.n_kv_heads * kv_head_dim]  # 取前 n_kv_heads*hd 维

        scores = self._indexer.score_blocks(proxy_q, K_blocks, token_gqa_ids)
        selection = self._indexer.select_topk(scores, per_group=True)

        t_index = time.time() - t_index_start

        # 3. Main Branch: 精确块稀疏注意力
        t_attn_start = time.time()

        # 生成 per-head GQA group IDs (16 heads, 4 groups)
        head_gqa_ids = np.arange(self.n_query_heads) % self.n_gqa_groups

        result = self._attention.forward(
            x, K, V, gqa_group_ids=head_gqa_ids,
            causal=kwargs.get("causal", kwargs.get("is_causal", False)),
        )

        t_attn = time.time() - t_attn_start

        # 4. 统计
        speedup = self._indexer.estimate_speedup(n_kv_tokens)

        stats = MSAStats(
            mode=self.mode, n_tokens=n_kv_tokens,
            n_blocks=n_blocks, n_selected=len(selection.selected_blocks),
            compute_reduction=speedup["compute_reduction"],
            prefill_speedup_est=speedup["prefill_speedup_est"],
            decode_speedup_est=speedup["decode_speedup_est"],
            sparse_ratio=selection.selection_ratio,
            index_time_ms=t_index * 1000,
            attention_time_ms=t_attn * 1000,
            total_time_ms=(time.time() - t0) * 1000,
            group_scores={
                gid: float(scores[gid].max()) for gid in range(self._indexer.n_gqa_groups)
            },
        )
        self._stats_history.append(stats)

        output = result.output.reshape(N, -1) if result.output.ndim == 3 else result.output

        if return_stats:
            return output, stats
        return output, None

    def benchmark_msa_vs_dense(self, n_tokens: int,
                                 dim_q: int = 1024,
                                 dim_kv: int = None,
                                 n_trials: int = 5) -> Dict[str, Any]:
        """基准测试: MSA 稀疏 vs 全注意力

        Args:
            n_tokens: token 数
            dim_q: Q 维度
            dim_kv: K/V 维度 (None=同Q)
            n_trials: 试验次数

        Returns:
            对比报告
        """
        import time

        if dim_kv is None:
            dim_kv = dim_q

        Q = np.random.randn(n_tokens, dim_q).astype(np.float32)
        K = np.random.randn(n_tokens, dim_kv).astype(np.float32)
        V = np.random.randn(n_tokens, dim_kv).astype(np.float32)

        # 全注意力: QK^T 要求 Q,K 同维度, 使用公共 dim
        common_dim = min(dim_q, dim_kv)
        dense_times = []
        for _ in range(n_trials):
            t0 = time.time()
            scores = Q[:, :common_dim] @ K[:, :common_dim].T / np.sqrt(common_dim)
            attn = scores - scores.max(axis=-1, keepdims=True)
            attn = np.exp(attn)
            attn /= attn.sum(axis=-1, keepdims=True)
            _out = attn @ V[:, :common_dim]
            dense_times.append((time.time() - t0) * 1000)

        # MSA 稀疏
        sparse_times = []
        for _ in range(n_trials):
            t0 = time.time()
            self.forward(Q, K, V, return_stats=False)
            sparse_times.append((time.time() - t0) * 1000)

        return {
            "n_tokens": n_tokens,
            "dense_avg_ms": round(float(np.mean(dense_times)), 2),
            "sparse_avg_ms": round(float(np.mean(sparse_times)), 2),
            "speedup": round(
                float(np.mean(dense_times)) / max(float(np.mean(sparse_times)), 1e-3), 1,
            ),
            "compute_reduction": round(self._indexer.compute_sparsity_ratio(n_tokens), 1),
            "sparse_ratio": round(
                self.topk * self.block_size * self._indexer.n_gqa_groups / n_tokens, 4,
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "mode": self.mode, "forward_count": self._forward_count,
            "block_size": self.block_size, "topk": self.topk,
            "n_query_heads": self.n_query_heads, "n_kv_heads": self.n_kv_heads,
            "indexer": self._indexer.get_statistics(),
            "attention": self._attention.get_statistics(),
            "last_stats": self._stats_history[-1].to_dict() if self._stats_history else None,
        }


__all__ = ["MSAAdapter", "MSAStats"]
