# -*- coding: utf-8 -*-
"""[P455] 长期记忆两层压缩：语义聚类记忆块 + 记忆路由器

对齐 Gemini KV 两层记忆参考：工作记忆（近窗口高精度 KV，即现有
KV cache/radix，P453 量化）由模型前向承担；长期记忆在这里做
**语义聚类压缩成记忆块**（簇中心代表一段记忆，降存储），并由
**记忆路由器**按当前输入选出最相关记忆块（供注入工作记忆补充）。

与现有记忆机制分工（复用不重造）：
  - hippocampus（L4_1_models/memory）负责检索式记忆（store/retrieve）
  - memory_to_corpus（本层）负责记忆→训练语料
  - 本组件负责长期记忆的**压缩存储 + 语义路由**（Gemini 参考点）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("memory_compression")


class MemoryCompressor:
    """长期记忆语义聚类压缩：向量簇 → 压缩记忆块。

    贪心阈值聚类：以未分配向量为种子，与其 cosine 相似度 > threshold
    的向量聚为一簇，簇中心（均值）作为压缩记忆块。压缩率 =
    1 - 块数/向量数（向量级 → 块级存储）。
    """

    def __init__(self, method: str = "cosine_threshold",
                 threshold: float = 0.85,
                 max_blocks: int = 256):
        self.method = method
        self.threshold = float(threshold)
        self.max_blocks = int(max_blocks)
        self._blocks: List[Dict[str, Any]] = []
        self._stats: Dict[str, Any] = {}

    def compress(self, vectors: torch.Tensor,
                 texts: Optional[List[str]] = None) -> Dict[str, Any]:
        """压缩记忆向量为聚类记忆块。

        Args:
            vectors: [n, dim] 记忆向量（n 条记忆）。
            texts: 可选，每条记忆的文本，用于块代表文本。

        Returns:
            {blocks, vectors, compressed, saved, method}
        """
        self._blocks = []
        n = int(vectors.shape[0])
        if n == 0:
            self._stats = {"blocks": 0, "vectors": 0, "compressed": 0.0}
            return dict(self._stats)

        vn = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        assigned = torch.zeros(n, dtype=torch.bool)
        blocks: List[Dict[str, Any]] = []
        for i in range(n):
            if assigned[i]:
                continue
            sim = vn[i] @ vn.T  # 种子与全部向量的 cosine
            members = (sim > self.threshold).nonzero(as_tuple=True)[0]
            members = members[~assigned[members]]
            if members.numel() == 0:
                members = torch.tensor([i], dtype=torch.long)
            texts_m = None
            if texts is not None:
                texts_m = [texts[int(m)] for m in members.tolist()
                           if int(m) < len(texts)]
            blocks.append({
                "centroid": vectors[members].mean(dim=0),
                "count": int(members.numel()),
                "members": members.tolist(),
                "text": (texts_m[0] if texts_m else None),
            })
            assigned[members] = True
            if len(blocks) >= self.max_blocks:
                break

        self._blocks = blocks
        self._stats = {
            "blocks": len(blocks),
            "vectors": n,
            "compressed": 1.0 - len(blocks) / max(n, 1),
            "saved": n - len(blocks),
            "method": self.method,
        }
        return dict(self._stats)

    def blocks(self) -> List[Dict[str, Any]]:
        """压缩后的记忆块（centroid=块中心向量，count=簇内记忆数）。"""
        return self._blocks

    def stats(self) -> Dict[str, Any]:
        return dict(self._stats)


class MemoryRouter:
    """记忆路由器：按输入 query 选出最相关的压缩记忆块（top-k）。

    语义路由：query 向量与各记忆块中心做 cosine 相似度，返回得分最高的
    top_k 块。调用方把被选块注入工作记忆（长期记忆补充上下文）。
    """

    def __init__(self, top_k: int = 3):
        self.top_k = int(top_k)

    def route(self, query_vec: torch.Tensor,
              blocks: Optional[List[Dict[str, Any]]] = None
              ) -> List[Tuple[int, float]]:
        """路由 query 到记忆块，返回 [(block_idx, score)]，按得分降序。"""
        blocks = blocks if blocks is not None else []
        if not blocks:
            return []
        q = query_vec.detach() / query_vec.detach().norm().clamp_min(1e-9)
        scored: List[Tuple[int, float]] = []
        for idx, b in enumerate(blocks):
            c = b["centroid"].detach() / b["centroid"].detach().norm().clamp_min(1e-9)
            scored.append((idx, float(q @ c)))
        scored.sort(key=lambda x: -x[1])
        return scored[: self.top_k]


__all__ = ["MemoryCompressor", "MemoryRouter"]
