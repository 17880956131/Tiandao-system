# -*- coding: utf-8 -*-
"""检索层 — 知识查询、混合检索、语义桥接

HybridRetriever 三路混合检索:
  1. 密集检索 (Dense): 向量余弦相似度
  2. 稀疏检索 (Sparse): TF-IDF / BM25 关键词匹配 + SQLite FTS5 全文检索
  3. 规则过滤 (Filter): metadata 结构化过滤
"""

from common.L4_1_models.cognitive.retrieval.knowledge_queries import weighted_aggregate
from common.L4_1_models.cognitive.retrieval.hybrid_retriever import (
    HybridRetriever,
    SparseIndex,
    FTS5Index,
    RuleFilter,
)
from common.L4_1_models.cognitive.retrieval.semantic_bridge import (
    ExperienceEntry, BridgeResult, SemanticBridge,
)

__all__ = [
    "weighted_aggregate",
    "HybridRetriever",
    "SparseIndex",
    "FTS5Index",
    "RuleFilter",
    "ExperienceEntry", "BridgeResult", "SemanticBridge",
]
