# -*- coding: utf-8 -*-
"""HybridRetriever — 混合检索器

实现三路混合检索:
  1. 密集检索 (Dense):     向量余弦相似度
  2. 稀疏检索 (Sparse):    TF-IDF / BM25 关键词匹配
  3. 规则过滤 (Filter):    metadata 结构化过滤

融合策略: dense_weight * dense_score + sparse_weight * sparse_score
          + filter_boost (规则命中加权)

参考:
  - Colibri HybridSearcher 三通道融合
  - CodeGraph 6 通道混合搜索
  - 天道 BaseRetriever 统一接口
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)

# Native 加速层（可选，DLL 不可用时自动降级到 Python 实现）
try:
    from common.L4_1_models.native.memory import (
        VectorIndex as NativeVectorIndex,
        NATIVE_MEMORY_AVAILABLE,
        DIST_COSINE,
    )
except Exception as e:
    _logger.debug("hybrid_retriever 执行失败: %s", e)
    NativeVectorIndex = None
    NATIVE_MEMORY_AVAILABLE = False


class SparseIndex:
    """稀疏检索索引 — TF-IDF / BM25 关键词检索

    轻量级实现, 无需外部向量数据库依赖.
    支持: 倒排索引 + TF-IDF 评分 + 模糊匹配.
    """

    def __init__(self):
        self._doc_count: int = 0
        self._doc_lengths: Dict[str, int] = {}
        self._sum_doc_lengths: int = 0
        self._avg_doc_length: float = 0.0
        self._inverted_index: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self._doc_terms: Dict[str, Counter] = {}
        self._corpus: Dict[str, str] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        tokens = self._tokenize(text)
        term_freq = Counter(tokens)
        self._doc_count += 1
        doc_len = len(tokens)
        self._doc_lengths[doc_id] = doc_len
        self._sum_doc_lengths += doc_len
        self._corpus[doc_id] = text
        self._doc_terms[doc_id] = term_freq

        for term, freq in term_freq.items():
            self._inverted_index[term].append((doc_id, freq))

        # [P1038-S33] 增量维护文档长度均值（O(1)/doc），消除此前每条全量
        # sum(_doc_lengths.values()) 的 O(N²)；BM25 打分公式与口径不变。
        self._avg_doc_length = self._sum_doc_lengths / max(self._doc_count, 1)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if self._doc_count == 0:
            return []

        query_tokens = self._tokenize(query)
        scores: Dict[str, float] = defaultdict(float)

        for token in query_tokens:
            candidates = self._inverted_index.get(token, [])
            if not candidates:
                fuzzy_matches = self._fuzzy_search(token)
                for fuzzy_term in fuzzy_matches:
                    candidates.extend(self._inverted_index.get(fuzzy_term, []))

            for doc_id, freq in candidates:
                doc_len = self._doc_lengths.get(doc_id, 1)
                idf = math.log((self._doc_count + 1) / (len(self._inverted_index.get(token, [])) + 1))
                tf_norm = freq * (1.5 + 1) / (freq + 1.5 * (1 - 0.75) + 0.75 * doc_len / max(self._avg_doc_length, 1))
                scores[doc_id] += idf * tf_norm

        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower().strip()
        tokens = re.findall(r'[\w]+', text)
        return tokens

    def _fuzzy_search(self, token: str, max_dist: int = 2) -> List[str]:
        matches = []
        for term in self._inverted_index:
            if abs(len(term) - len(token)) <= max_dist:
                common = sum(1 for a, b in zip(term, token) if a == b)
                if len(term) > 0 and common / max(len(term), len(token)) >= 0.6:
                    matches.append(term)
        return matches[:5]

    def clear(self) -> None:
        self._doc_count = 0
        self._doc_lengths.clear()
        self._sum_doc_lengths = 0
        self._avg_doc_length = 0.0
        self._inverted_index.clear()
        self._doc_terms.clear()
        self._corpus.clear()


class FTS5Index:
    """SQLite FTS5 全文检索索引

    利用 SQLite 内置 FTS5 扩展实现高性能全文检索.
    支持: 中文分词 (jieba 可选) + 高亮 + BM25 排名.
    """

    def __init__(self, db_path: Optional[str] = None):
        self._db_path = db_path or ":memory:"
        self._conn: Optional[sqlite3.Connection] = None
        self._initialized = False
        # [P1026] 跨线程安全：Flask 请求线程 ≠ 索引加载线程时 sqlite 默认
        # "same thread" 亲和要求会抛 ProgrammingError（live 实测：
        # vector_search 500 "SQLite objects created in a thread can only be
        # used in that same thread"）。in-memory FTS5 无法按线程各建连接
        # （否则每个线程看到独立空库）→ 单连接 + check_same_thread=False
        # + RLock 串行化，跨线程可用且读一致。
        self._lock = threading.RLock()

    def initialize(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS documents
                USING fts5(doc_id, content, metadata, tokenize='unicode61')
            """)
            self._initialized = True

    def add_document(self, doc_id: str, content: str, metadata: str = "") -> None:
        if not self._initialized:
            self.initialize()
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT OR REPLACE INTO documents(doc_id, content, metadata) "
                    "VALUES (?, ?, ?)",
                    (doc_id, content, metadata)
                )
                self._conn.commit()
        except Exception as e:
            _logger.warning("add_document 执行失败: %s", e)

    def index_batch(
        self,
        documents: List[Tuple[str, str, str]],
    ) -> None:
        """批量装配：单事务内逐条 INSERT，结束一次 commit。

        [P1038-S33] 消除此前 `add_document` 每条 INSERT 后单独 commit 的逐行
        事务开销；FTS5 检索 SQL / rank 打分口径不变。单条 `add_document`
        接口保留可用，供增量写入路径继续使用。
        """
        if not documents:
            return
        if not self._initialized:
            self.initialize()
        try:
            with self._lock:
                for doc_id, content, metadata in documents:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO documents(doc_id, content, metadata) "
                        "VALUES (?, ?, ?)",
                        (doc_id, content, metadata),
                    )
                self._conn.commit()
        except Exception as e:
            _logger.warning("index_batch 执行失败: %s", e)
            try:
                self._conn.rollback()
            except Exception as e:  # noqa: BLE001 — 回滚失败不抛出
                _logger.warning("index_batch 执行失败: %s", e)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if not self._initialized:
            self.initialize()
        with self._lock:
            try:
                escaped_query = self._escape_fts_query(query)
                # [P1026] 原表达式 `rank * -1.0 / rank` 恒等于 -1.0（归一化后
                # 所有命中 score 恒 1.0，FTS5 信号退化，实测确认）；FTS5 rank
                # 越小越优且为负值 → score = -rank，按最大值归一化。
                sql = """
                    SELECT doc_id, -rank AS score
                    FROM documents
                    WHERE documents MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """
                cursor = self._conn.execute(sql, (escaped_query, top_k))
                results = [(row[0], float(row[1])) for row in cursor.fetchall()]
                if not results:
                    return self._fallback_search(query, top_k)
                max_score = max((r for _, r in results), default=1.0)
                if max_score <= 0:
                    max_score = 1.0
                normalized = [(doc_id, score / max_score) for doc_id, score in results]
                return normalized
            except (sqlite3.OperationalError, sqlite3.ProgrammingError) as e:
                _logger.debug("search 执行失败: %s", e)
                return self._fallback_search(query, top_k)

    def _escape_fts_query(self, query: str) -> str:
        tokens = re.findall(r'[\w]+', query.lower())
        if not tokens:
            return query
        return " ".join(f'"{t}"' for t in tokens)

    def _fallback_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        try:
            with self._lock:
                like_pattern = f"%{query.lower()}%"
                cursor = self._conn.execute("""
                    SELECT doc_id, content FROM documents
                    WHERE LOWER(content) LIKE ?
                    LIMIT ?
                """, (like_pattern, top_k * 3))
                results = []
                for row in cursor.fetchall():
                    doc_id, content = row
                    content_lower = content.lower()
                    query_lower = query.lower()
                    if query_lower in content_lower:
                        score = 0.8
                    else:
                        score = 0.3
                    results.append((doc_id, score))
                return results[:top_k]
        except Exception as e:
            _logger.debug("_fallback_search 执行失败: %s", e)
            return []

    def clear(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.execute("DELETE FROM documents")
                self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None
                self._initialized = False


class RuleFilter:
    """规则过滤器 — metadata 结构化过滤

    支持:
      - 精确匹配 (exact)
      - 范围匹配 (range)
      - 包含匹配 (contains)
      - 正则匹配 (regex)
    """

    def __init__(self):
        self._rules: List[Dict[str, Any]] = []

    def add_rule(
        self,
        field: str,
        operator: str = "exact",
        value: Any = None,
        boost: float = 0.1,
    ) -> None:
        self._rules.append({
            "field": field,
            "operator": operator,
            "value": value,
            "boost": boost,
        })

    def filter_and_boost(
        self, metadata: Dict[str, Any]
    ) -> Tuple[bool, float]:
        boost = 0.0
        for rule in self._rules:
            field_val = metadata.get(rule["field"])
            if field_val is None:
                continue

            match = self._evaluate(field_val, rule["operator"], rule["value"])
            if match:
                boost += rule["boost"]
            elif rule["operator"] == "exact" and field_val is not None:
                pass

        return True, boost

    def _evaluate(self, field_val: Any, operator: str, value: Any) -> bool:
        try:
            if operator == "exact":
                return field_val == value
            elif operator == "contains":
                if isinstance(field_val, (list, tuple, set)):
                    return value in field_val
                elif isinstance(field_val, str):
                    return str(value).lower() in field_val.lower()
                return False
            elif operator == "range":
                if isinstance(value, (list, tuple)) and len(value) == 2:
                    return value[0] <= field_val <= value[1]
                return False
            elif operator == "regex":
                return bool(re.search(str(value), str(field_val), re.IGNORECASE))
            else:
                return False
        except Exception as e:
            _logger.warning("_evaluate 执行失败: %s", e)
            return False

    def clear(self) -> None:
        self._rules.clear()


class HybridRetriever(BaseModule):
    """混合检索器 — 三路融合

    融合策略:
      final_score = dense_weight * dense_score
                  + sparse_weight * sparse_score
                  + filter_boost (规则命中加权, max=0.3)

    用法:
        retriever = HybridRetriever(dense_weight=0.7, sparse_weight=0.3)
        retriever.index_documents(memory_store)
        results = retriever.retrieve(
            query_embedding=query_vec,
            query_text="查询文本",
            candidates=candidates,
            metadata_filters=[{"field": "type", "operator": "exact", "value": "memory"}]
        )
    """

    def __init__(
        self,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        embedding_dim: int = 768,
        use_fts5: bool = True,
        fts5_db_path: Optional[str] = None,
        use_native: Optional[bool] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.embedding_dim = embedding_dim

        self._sparse_index = SparseIndex()
        self._fts5_index = FTS5Index(db_path=fts5_db_path) if use_fts5 else None
        self._rule_filter = RuleFilter()

        self._doc_embeddings: Dict[str, np.ndarray] = {}
        self._doc_metadata: Dict[str, Dict[str, Any]] = {}

        # Native 加速（可选）：C++ VectorIndex 加速密集向量检索
        # use_native=None → 由 UnifiedAccelCoordinator 统一调度（协同联动）
        # use_native=True/False → 调用方显式指定
        # DLL 不可用时自动降级到 Python 实现
        if use_native is None:
            try:
                from common.L4_1_models.native import should_use_native
                use_native = should_use_native("vector_search")
            except Exception as e:  # noqa: BLE001 — L8：协调层不可用时保守不用
                _logger.warning("__init__ 执行失败: %s", e)
                use_native = False
        self._use_native = (
            use_native and NATIVE_MEMORY_AVAILABLE and NativeVectorIndex is not None
        )
        self._native_index: Optional[NativeVectorIndex] = None
        self._native_id_map: Dict[int, str] = {}  # native int id -> doc_id
        self._native_next_id: int = 0
        if self._use_native:
            try:
                self._native_index = NativeVectorIndex(
                    dim=embedding_dim, dist_type=DIST_COSINE
                )
            except Exception as e:
                _logger.warning("__init__ 执行失败: %s", e)
                self._use_native = False
                self._native_index = None

    def index_document(
        self,
        doc_id: str,
        embedding: np.ndarray,
        text: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._doc_embeddings[doc_id] = embedding
        if metadata:
            self._doc_metadata[doc_id] = metadata
        if text:
            self._sparse_index.add_document(doc_id, text)
            if self._fts5_index:
                meta_str = str(metadata) if metadata else ""
                self._fts5_index.add_document(doc_id, text, meta_str)

        # 添加到 native 索引（如果可用）
        if self._use_native and self._native_index is not None:
            native_id = self._native_next_id
            vec = np.ascontiguousarray(embedding, dtype=np.float32)
            if self._native_index.add(vec, native_id):
                self._native_id_map[native_id] = doc_id
                self._native_next_id += 1

    def index_batch(
        self,
        documents: List[Tuple[str, np.ndarray, str, Optional[Dict[str, Any]]]],
    ) -> None:
        # [P1038-S33] FTS5 走批量单事务装配；稀疏索引逐条增量维护均值；
        # 密集向量 / native 索引仍按文档逐条写入（无逐行事务开销）。
        fts_rows: List[Tuple[str, str, str]] = []
        for doc_id, embedding, text, metadata in documents:
            self._doc_embeddings[doc_id] = embedding
            if metadata:
                self._doc_metadata[doc_id] = metadata
            if text:
                self._sparse_index.add_document(doc_id, text)
                if self._fts5_index:
                    meta_str = str(metadata) if metadata else ""
                    fts_rows.append((doc_id, text, meta_str))
            if self._use_native and self._native_index is not None:
                native_id = self._native_next_id
                vec = np.ascontiguousarray(embedding, dtype=np.float32)
                if self._native_index.add(vec, native_id):
                    self._native_id_map[native_id] = doc_id
                    self._native_next_id += 1
        if self._fts5_index and fts_rows:
            self._fts5_index.index_batch(fts_rows)

    def add_filter_rule(
        self,
        field: str,
        operator: str = "exact",
        value: Any = None,
        boost: float = 0.1,
    ) -> None:
        self._rule_filter.add_rule(field, operator, value, boost)

    def retrieve(
        self,
        query_embedding: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        candidates: Optional[List[Tuple[str, np.ndarray]]] = None,
        top_k: int = 5,
        metadata_filters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[str, float]]:
        if metadata_filters:
            for mf in metadata_filters:
                self._rule_filter.add_rule(
                    mf.get("field", ""),
                    mf.get("operator", "exact"),
                    mf.get("value"),
                    mf.get("boost", 0.1),
                )

        candidate_ids = set()
        candidate_embeddings: Dict[str, np.ndarray] = {}

        if candidates:
            for cid, emb in candidates:
                candidate_ids.add(cid)
                candidate_embeddings[cid] = emb
        else:
            candidate_ids = set(self._doc_embeddings.keys())
            candidate_embeddings = dict(self._doc_embeddings)

        results: Dict[str, Dict[str, float]] = {}

        if query_embedding is not None and len(query_embedding) > 0:
            # Native 加速路径：无 candidates 过滤时使用 C++ 向量索引
            use_native_dense = (
                self._use_native
                and self._native_index is not None
                and not candidates  # 仅在全量检索时使用 native
            )
            if use_native_dense:
                try:
                    q = np.ascontiguousarray(query_embedding, dtype=np.float32)
                    native_results = self._native_index.search(q, k=top_k * 3)
                    for native_id, dist in native_results:
                        cid = self._native_id_map.get(native_id)
                        if cid is None:
                            continue
                        # native 返回的是距离 (1 - cosine), 转换为相似度
                        dense_score = 1.0 - dist
                        if cid not in results:
                            results[cid] = {"dense": 0.0, "sparse": 0.0, "boost": 0.0}
                        results[cid]["dense"] = max(results[cid]["dense"], dense_score)
                except Exception as e:
                    _logger.debug("retrieve 执行失败: %s", e)
                    # native 搜索失败，回退到 Python 实现
                    use_native_dense = False

            if not use_native_dense:
                for cid in candidate_ids:
                    if cid not in candidate_embeddings:
                        continue
                    emb = candidate_embeddings[cid]
                    dense_score = self._cosine_similarity(query_embedding, emb)
                    if cid not in results:
                        results[cid] = {"dense": 0.0, "sparse": 0.0, "boost": 0.0}
                    results[cid]["dense"] = max(results[cid]["dense"], dense_score)

        if query_text:
            sparse_results = self._sparse_index.search(query_text, top_k=top_k * 3)
            for cid, score in sparse_results:
                if cid not in candidate_ids:
                    continue
                if cid not in results:
                    results[cid] = {"dense": 0.0, "sparse": 0.0, "boost": 0.0}
                results[cid]["sparse"] = max(results[cid]["sparse"], score)

            if self._fts5_index:
                fts5_results = self._fts5_index.search(query_text, top_k=top_k * 3)
                for cid, score in fts5_results:
                    if cid not in candidate_ids:
                        continue
                    if cid not in results:
                        results[cid] = {"dense": 0.0, "sparse": 0.0, "boost": 0.0}
                    results[cid]["sparse"] = max(results[cid]["sparse"], score * 0.8)

        for cid in candidate_ids:
            meta = self._doc_metadata.get(cid, {})
            _, boost = self._rule_filter.filter_and_boost(meta)
            if cid not in results:
                results[cid] = {"dense": 0.0, "sparse": 0.0, "boost": 0.0}
            results[cid]["boost"] = boost

        final_scores: List[Tuple[str, float]] = []
        for cid, scores in results.items():
            dense_s = scores["dense"]
            sparse_s = scores["sparse"]
            boost = scores["boost"]
            final = self.dense_weight * dense_s + self.sparse_weight * sparse_s + min(boost, 0.3)
            final_scores.append((cid, final))

        final_scores.sort(key=lambda x: x[1], reverse=True)
        return final_scores[:top_k]

    def _cosine_similarity(
        self, a: np.ndarray, b: np.ndarray
    ) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": len(self._doc_embeddings),
            "embedding_dim": self.embedding_dim,
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "sparse_index_size": self._sparse_index._doc_count,
            "fts5_enabled": self._fts5_index is not None,
            "rule_count": len(self._rule_filter._rules),
            "native_accelerated": self._use_native,
        }

    def clear(self) -> None:
        self._sparse_index.clear()
        if self._fts5_index:
            self._fts5_index.clear()
        self._rule_filter.clear()
        self._doc_embeddings.clear()
        self._doc_metadata.clear()
        # 重建 native 索引
        if self._use_native and self._native_index is not None:
            self._native_index.close()
            self._native_index = NativeVectorIndex(
                dim=self.embedding_dim, dist_type=DIST_COSINE
            )
            self._native_id_map.clear()
            self._native_next_id = 0

    def close(self) -> None:
        self.clear()
        if self._native_index is not None:
            self._native_index.close()
            self._native_index = None
        if self._fts5_index:
            self._fts5_index.close()

    def forward(
        self,
        query_embedding: Optional[np.ndarray] = None,
        query_text: Optional[str] = None,
        candidates: Optional[List[Tuple[str, np.ndarray]]] = None,
        top_k: int = 5,
        metadata_filters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[str, float]]:
        return self.retrieve(
            query_embedding=query_embedding,
            query_text=query_text,
            candidates=candidates,
            top_k=top_k,
            metadata_filters=metadata_filters,
        )


__all__ = [
    "SparseIndex",
    "FTS5Index",
    "RuleFilter",
    "HybridRetriever",
]
