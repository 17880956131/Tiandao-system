# -*- coding: utf-8 -*-
"""[P1026] KnowledgeVectorStore — 知识图谱语义向量库（真实加载 / 持久化 / 可查询）

背景（P1023/P1024 遗留 P2）：`/api/system/ping` 的 `vs_ready` 原先只表示
"virtual_screen 已装配"，与"语义检索真可用"无关；仓库里已有 `HybridRetriever`
（dense 余弦 + sparse BM25 + FTS5），但**全库无任何生产入口实例化它**，也没有持久化
向量索引 → 语义检索从未真正加载过。

本模块职责（复用现有能力，不新建检索器/训练器，P145）：
1. 复用 `HybridRetriever` 作为向量库本体（dense+sparse+FTS5）。
2. 真实语料 = 知识图谱 `data/knowledge/knowledge_graph.json`（7334 节点 / 8316 triples）。
3. 真实稠密向量 = LSA（TF-IDF + jieba + TruncatedSVD 128 维），共现统计学出，非 hash 占位。
4. 索引持久化 `data/indexes/knowledge_vector_store/`（path_canon），启动从磁盘真实加载；
   KG 节点/边数变化 → 自动重建。
5. 自检（规则Q）：探针"人工智能"在本线程 + 新线程各查一次，均命中才 ready=True。
6. 诚实边界（P1026）：LSA 是统计共现语义非神经 embedding；OOV 真实 0 命中不伪造；
   查询延迟受后台训练负载影响；配置走 config_router，数据路径走 path_canon（P382）。"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L5_0_core.path_canon import path_canon

logger = logging.getLogger("KnowledgeVectorStore")

_INDEX_VERSION = 1
_MODEL_METHOD = "tfidf-lsa128+bm25+fts5"

# 缺省配置（config_router 不可用时的 L8 降级路径，保证不崩）
_DEFAULT_CFG: Dict[str, Any] = {
    "enabled": True,
    "storage_path": "data/indexes/knowledge_vector_store",
    "knowledge_graph_path": "data/knowledge/knowledge_graph.json",
    "lsa_dim": 128,
    "min_df": 1,
    "dense_weight": 0.7,
    "sparse_weight": 0.3,
    "top_k": 10,
    "probe_query": "人工智能",
    "probe_min_hits": 1,
    # [P1038-S33] 装配完成后由后台守护线程预热向量库；关闭则回退到
    # ping/调用方首次访问时同步懒加载的旧口径。
    "prewarm": True,
}


def _load_config() -> Dict[str, Any]:
    """[P327] 配置路由优先；路由不可用 → 缺省值（L8 不崩）。"""
    cfg = dict(_DEFAULT_CFG)
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config("model_knowledge_vector_store", required=False) or {}
        section = data.get("knowledge_vector_store", data) or {}
        for key in _DEFAULT_CFG:
            if key in section:
                cfg[key] = section[key]
    except Exception as exc:  # noqa: BLE001 — L8 配置不可用保留缺省
        logger.warning("向量库配置加载失败（用缺省）: %s", exc)
    return cfg


def _project_root() -> str:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
    return str(PROJECT_ROOT)


def _abs_path(rel_or_abs: str) -> str:
    """path_canon 输出的是相对路径；统一解析为绝对路径（不改变规则）。"""
    normalized = path_canon.canonicalize(str(rel_or_abs))
    if os.path.isabs(normalized):
        return normalized
    return os.path.join(_project_root(), normalized)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat if norm <= 0 else mat / norm
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


# [规则L/P1026] jieba 缓存落 data/cache/jieba（默认会写仓库根目录脏文件）
try:
    import jieba as _jieba
    os.makedirs(_abs_path("data/cache/jieba"), exist_ok=True)
    _jieba.dt.tmp_dir = _abs_path("data/cache/jieba")
except Exception as e:  # noqa: BLE001 — L8：缓存目录不可写/缺库不阻断
    logger.warning("vector_store 执行失败: %s", e)


class KnowledgeVectorStore:
    """知识图谱语义向量库（单例入口见 get_knowledge_vector_store）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg = config or _load_config()
        self.enabled = bool(self._cfg.get("enabled", True))
        self.storage_dir = _abs_path(self._cfg.get("storage_path",
                                                   _DEFAULT_CFG["storage_path"]))
        self.kg_path = _abs_path(self._cfg.get("knowledge_graph_path",
                                               _DEFAULT_CFG["knowledge_graph_path"]))
        self.dim = int(self._cfg.get("lsa_dim", 128))
        self.min_df = int(self._cfg.get("min_df", 1))
        self.dense_weight = float(self._cfg.get("dense_weight", 0.7))
        self.sparse_weight = float(self._cfg.get("sparse_weight", 0.3))
        self.default_top_k = int(self._cfg.get("top_k", 10))
        self.probe_query = str(self._cfg.get("probe_query", "人工智能"))
        self.probe_min_hits = int(self._cfg.get("probe_min_hits", 1))
        self.prewarm = bool(self._cfg.get("prewarm", True))

        self._retriever: Any = None       # HybridRetriever（向量库本体）
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._components: Optional[np.ndarray] = None  # (dim, vocab)
        self._doc_names: List[str] = []
        self._doc_ids: List[str] = []
        self._doc_texts: List[str] = []
        self._doc_types: List[str] = []
        self._doc_vectors: Optional[np.ndarray] = None
        self._meta: Dict[str, Any] = {}
        self._retriever_build_seconds: Optional[float] = None

        self.ready = False
        self.reason = "not_initialized"
        self.built_at = ""
        self.loaded_from_disk = False
        self.probe: Dict[str, Any] = {}
        self.search_calls = 0
        self._lock = threading.RLock()

    # ── 对外生命周期 ────────────────────────────────────────────
    def ensure(self, force_rebuild: bool = False) -> bool:
        """加载或构建索引。返回 ready（任何异常 → False + reason，不抛出）。"""
        if not self.enabled:
            self.reason = "knowledge_vector_store.enabled=false（配置关闭）"
            return False
        with self._lock:
            if self.ready and not force_rebuild:
                return True
            try:
                if not force_rebuild and self._load_persisted():
                    self.loaded_from_disk = True
                else:
                    self._build_index()
                self._assemble_retriever()
                self._self_check()
            except Exception as exc:  # noqa: BLE001 — L8：向量库不可用不阻断服务
                self.ready = False
                self.reason = f"向量库初始化失败: {type(exc).__name__}: {exc}"
                logger.warning("%s", self.reason)
            return self.ready

    # ── 语料构建 ───────────────────────────────────────────────
    @staticmethod
    def _tokenize(text: str) -> str:
        """中文 jieba 分词 + 其他语言按 \\w+；返回空格连接串供向量化/倒排。"""
        text = (text or "").strip()
        if not text:
            return ""
        try:
            import jieba
            tokens = [t.strip() for t in jieba.cut(text)]
        except Exception as e:  # noqa: BLE001 — L8：jieba 缺失 → 字符二元回退
            logger.debug("_tokenize 执行失败: %s", e)
            tokens = re.findall(r"[\u4e00-\u9fff]{1,2}|[A-Za-z0-9_]+", text)
        return " ".join(t.lower() for t in tokens if t.strip())

    def _load_kg(self) -> Dict[str, Any]:
        if not os.path.exists(self.kg_path):
            raise FileNotFoundError(f"知识图谱不存在: {self.kg_path}")
        with open(self.kg_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _node_name(node: Dict[str, Any]) -> str:
        return str(node.get("name") or node.get("label") or node.get("id") or "")

    def _build_corpus(self, kg: Dict[str, Any]) -> List[Tuple[str, str, str, str]]:
        """节点 → (doc_id, name, raw_text, type)。文本 = 名称 + 属性 + 邻接三元组。"""
        nodes = kg.get("nodes") or []
        edges = kg.get("edges") or []
        adjacency: Dict[str, List[str]] = {}
        for edge in edges:
            subj = str(edge.get("subject") or edge.get("source") or "")
            pred = str(edge.get("predicate") or edge.get("relation") or "")
            obj = str(edge.get("object") or edge.get("target") or "")
            if subj:
                adjacency.setdefault(subj, []).append(f"{pred} {obj}")
            if obj:
                adjacency.setdefault(obj, []).append(f"{subj} {pred}")
        corpus: List[Tuple[str, str, str, str]] = []
        for idx, node in enumerate(nodes):
            name = self._node_name(node)
            node_id = str(node.get("id") or name or f"node_{idx}")
            if not name:
                continue
            attrs = node.get("attributes") or node.get("properties") or {}
            attr_text = " ".join(str(v) for v in attrs.values()) if isinstance(attrs, dict) else ""
            relations = " ; ".join(adjacency.get(name, []) + adjacency.get(node_id, []))
            raw_text = " ".join(part for part in (name, attr_text, relations) if part)
            corpus.append((node_id, name, raw_text, str(node.get("type") or "")))
        return corpus

    # ── 构建 + 落盘 ────────────────────────────────────────────
    def _build_index(self) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        t0 = time.time()
        kg = self._load_kg()
        corpus = self._build_corpus(kg)
        if not corpus:
            raise ValueError("知识图谱语料为空，无法构建向量索引")
        seg_texts = [self._tokenize(item[2]) for item in corpus]
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=True,
                                     min_df=self.min_df)
        tfidf = vectorizer.fit_transform(seg_texts)
        k = max(2, min(self.dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        svd = TruncatedSVD(n_components=k, random_state=42, n_iter=7)
        doc_vectors = _l2_normalize(np.asarray(svd.fit_transform(tfidf), dtype=np.float32))
        self._apply_index(
            vocabulary={term: int(idx) for term, idx in vectorizer.vocabulary_.items()},
            idf=np.asarray(vectorizer.idf_, dtype=np.float32),
            components=np.asarray(svd.components_, dtype=np.float32),
            doc_vectors=doc_vectors,
            corpus=corpus,
            meta={
                "index_version": _INDEX_VERSION,
                "method": _MODEL_METHOD,
                "dim": int(doc_vectors.shape[1]),
                "vocab_size": int(tfidf.shape[1]),
                "doc_count": int(tfidf.shape[0]),
                "explained_variance": round(float(svd.explained_variance_ratio_.sum()), 4),
                "kg_path": self.kg_path,
                "kg_nodes": len(kg.get("nodes") or []),
                "kg_edges": len(kg.get("edges") or []),
                "kg_mtime": os.path.getmtime(self.kg_path),
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "build_seconds": round(time.time() - t0, 2),
            },
        )
        self._persist()
        self.loaded_from_disk = False
        logger.info("[P1026] 向量库已构建: %d 文档 / dim=%d / vocab=%d / %.1fs",
                    self._meta["doc_count"], self._meta["dim"],
                    self._meta["vocab_size"], self._meta["build_seconds"])

    def _apply_index(self, vocabulary: Dict[str, int], idf: np.ndarray,
                     components: np.ndarray, doc_vectors: np.ndarray,
                     corpus: List[Tuple[str, str, str, str]],
                     meta: Dict[str, Any]) -> None:
        self._vocab = vocabulary
        self._idf = idf
        self._components = components
        self._doc_ids = [item[0] for item in corpus]
        self._doc_names = [item[1] for item in corpus]
        self._doc_texts = [item[2] for item in corpus]
        self._doc_types = [item[3] for item in corpus]
        self._meta = meta
        self._doc_vectors = doc_vectors
        self.built_at = str(meta.get("built_at", ""))

    def _persist(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(self.storage_dir, "lsa_model.npz"),
            idf=self._idf, components=self._components,
            doc_vectors=self._doc_vectors,
        )
        payload = {
            "meta": self._meta,
            "vocabulary": self._vocab,
            "docs": [
                {"id": i, "name": n, "text": t, "type": ty}
                for i, n, t, ty in zip(self._doc_ids, self._doc_names,
                                       self._doc_texts, self._doc_types)
            ],
        }
        with open(os.path.join(self.storage_dir, "index.json"), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)

    # ── 从磁盘真实加载 ─────────────────────────────────────────
    def _load_persisted(self) -> bool:
        model_file = os.path.join(self.storage_dir, "lsa_model.npz")
        index_file = os.path.join(self.storage_dir, "index.json")
        if not (os.path.exists(model_file) and os.path.exists(index_file)):
            self.reason = "磁盘无持久化向量索引 → 触发重建（真实加载路径）"
            return False
        t0 = time.time()
        with open(index_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        meta = payload.get("meta") or {}
        docs = payload.get("docs") or []
        st = os.stat(self.kg_path) if os.path.exists(self.kg_path) else None
        if meta.get("index_version") != _INDEX_VERSION:
            self.reason = "索引版本不符 → 重建"
            return False
        kg_nodes, kg_edges = self._kg_counts()
        if st is not None and (int(meta.get("kg_nodes", -1)) != kg_nodes
                               or int(meta.get("kg_edges", -1)) != kg_edges):
            self.reason = "知识图谱节点/边数已变化 → 重建"
            return False
        with np.load(model_file) as arrays:
            idf = np.asarray(arrays["idf"], dtype=np.float32)
            components = np.asarray(arrays["components"], dtype=np.float32)
            doc_vectors = np.asarray(arrays["doc_vectors"], dtype=np.float32)
        if len(docs) == 0 or doc_vectors.shape[0] != len(docs):
            self.reason = "索引文件与文档数不一致 → 重建"
            return False
        corpus = [(d.get("id", ""), d.get("name", ""), d.get("text", ""), d.get("type", ""))
                  for d in docs]
        self._apply_index(vocabulary=payload.get("vocabulary") or {}, idf=idf,
                          components=components, doc_vectors=doc_vectors,
                          corpus=corpus, meta=meta)
        logger.info("[P1026] 向量库已从磁盘加载: %d 文档 / dim=%d / %.2fs",
                    len(docs), doc_vectors.shape[1], time.time() - t0)
        return True

    def _kg_counts(self) -> Tuple[int, int]:
        """轻量读取 KG 节点/边数（仅用于索引新鲜度校验，失败 → (-1,-1)）。"""
        try:
            with open(self.kg_path, "r", encoding="utf-8") as handle:
                kg = json.load(handle)
            return int(len(kg.get("nodes") or [])), int(len(kg.get("edges") or []))
        except Exception as e:  # noqa: BLE001 — L8 校验失败不阻断加载
            logger.warning("_kg_counts 执行失败: %s", e)
            return -1, -1

    # ── 向量库本体装配（复用 HybridRetriever）────────────────────
    def _assemble_retriever(self) -> None:
        from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
        t0 = time.time()
        retriever = HybridRetriever(
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            embedding_dim=int(self._doc_vectors.shape[1]),
            use_fts5=True,
            use_native=False,
        )
        batch = []
        for idx, doc_id in enumerate(self._doc_ids):
            seg_text = self._tokenize(self._doc_texts[idx])
            batch.append((doc_id, self._doc_vectors[idx], seg_text,
                          {"name": self._doc_names[idx], "type": self._doc_types[idx]}))
        retriever.index_batch(batch)
        self._retriever = retriever
        self._retriever_build_seconds = round(time.time() - t0, 2)
        stats = retriever.get_stats()
        logger.info("[P1026] HybridRetriever 索引装配完成: %s / %.2fs",
                    stats, self._retriever_build_seconds)

    # ── 查询编码 / 检索 ────────────────────────────────────────
    def _encode_query(self, text: str) -> np.ndarray:
        """TF-IDF(复用训练期 vocabulary/idf) → SVD 投影 → L2 归一化。"""
        seg = self._tokenize(text)
        counts: Dict[int, float] = {}
        for term in seg.split(" "):
            term = term.strip()
            if not term:
                continue
            idx = self._vocab.get(term)
            if idx is not None:
                counts[idx] = counts.get(idx, 0.0) + 1.0
        vec = np.zeros(len(self._idf), dtype=np.float32)
        for idx, count in counts.items():
            vec[idx] = count * float(self._idf[idx])
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        projected = self._components @ vec  # (dim, vocab) @ (vocab,) → (dim,)
        return _l2_normalize(np.asarray(projected, dtype=np.float32))

    def query(self, text: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """真实检索：返回 [{rank,id,name,type,score,snippet}]；未就绪 → []。"""
        if not self.ready:
            return []
        return self._search(text, top_k=top_k)

    def _search(self, text: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """内部检索实现（不检查 ready，供自检探测复用）。"""
        if self._retriever is None or not (text or "").strip():
            return []
        top_k = int(top_k or self.default_top_k)
        seg_query = self._tokenize(text)
        query_vec = self._encode_query(text)
        self.search_calls += 1
        hits = self._retriever.retrieve(query_embedding=query_vec, query_text=seg_query,
                                        top_k=top_k)
        id_to_row = {doc_id: i for i, doc_id in enumerate(self._doc_ids)}
        results: List[Dict[str, Any]] = []
        for doc_id, score in hits:
            if float(score) <= 0.0:
                continue
            row = id_to_row.get(doc_id)
            if row is None:
                continue
            raw = self._doc_texts[row]
            results.append({
                "rank": len(results) + 1,
                "id": doc_id,
                "name": self._doc_names[row],
                "type": self._doc_types[row],
                "score": round(float(score), 4),
                "snippet": raw[:120],
            })
        return results

    # ── 自检（规则Q：活着 ≠ 有效）────────────────────────────────
    def _self_check(self) -> None:
        """探针自检：加载线程 + 新线程各查一次。

        [P1026 live 回归] 首版只在本线程跑探针 → ready=True，但 Flask 请求
        线程调用 FTS5 时踩 sqlite 线程亲和（live 500）。现双线程自检，把
        "跨线程可查"纳入 ready 判据，避免"加载线程能查 = 有效"的假就绪。
        """
        probe_hits = self._search(self.probe_query, top_k=3)
        cross: Dict[str, Any] = {"ok": False, "hits": 0, "error": ""}

        def _probe_in_thread() -> None:
            try:
                cross["hits"] = len(self._search(self.probe_query, top_k=3))
                cross["ok"] = True
            except Exception as exc:  # noqa: BLE001 — 自检捕获，转为 ready=False
                cross["error"] = f"{type(exc).__name__}: {exc}"

        worker = threading.Thread(target=_probe_in_thread, name="kvstore-probe",
                                  daemon=True)
        worker.start()
        worker.join(timeout=30.0)
        self.probe = {
            "query": self.probe_query,
            "hits": len(probe_hits),
            "cross_thread_ok": bool(cross["ok"]),
            "cross_thread_hits": int(cross["hits"]),
            "cross_thread_error": cross["error"],
            "top": [item["name"][:40] for item in probe_hits],
        }
        min_hits = max(1, self.probe_min_hits)
        if len(probe_hits) >= min_hits and cross["ok"] and cross["hits"] >= min_hits:
            self.ready = True
            self.reason = "ok"
        else:
            self.ready = False
            self.reason = (f"探针未过（{self.probe_query!r} 本线程 {len(probe_hits)} hits/"
                           f"跨线程 ok={cross['ok']} hits={cross['hits']}，要求 ≥{min_hits}）")

    # ── 状态 ──────────────────────────────────────────────────
    def status(self) -> Dict[str, Any]:
        doc_vectors = self._doc_vectors
        dim = int(doc_vectors.shape[1]) if doc_vectors is not None else 0
        return {
            "ready": bool(self.ready),
            "reason": self.reason,
            "method": self._meta.get("method", _MODEL_METHOD),
            "docs": len(self._doc_ids),
            "dim": dim,
            "vocab_size": len(self._vocab),
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "loaded_from_disk": bool(self.loaded_from_disk),
            "built_at": self.built_at,
            "build_seconds": self._meta.get("build_seconds"),
            "retriever_build_seconds": getattr(self, "_retriever_build_seconds", None),
            "explained_variance": self._meta.get("explained_variance"),
            "probe": self.probe,
            "search_calls": self.search_calls,
            "storage": self.storage_dir,
            "kg_path": self.kg_path,
        }


# ── 单例入口（供 ping / API 路由 / 工具复用）────────────────────
_STORE: Optional[KnowledgeVectorStore] = None
_STORE_LOCK = threading.Lock()
_RETRY_COOLDOWN_SEC = 60.0
_LAST_FAILURE_AT = 0.0

# [P1038-S33] 后台预热状态：守护线程幂等触发，ping 只读当前就绪态、
# 不再在请求线程内同步等待索引装配。
_PREWARM_LOCK = threading.Lock()
_PREWARM_STARTED = False
_PREWARM_THREAD: Optional[threading.Thread] = None


def get_knowledge_vector_store(force_rebuild: bool = False) -> KnowledgeVectorStore:
    """懒加载单例：首次调用真实加载/构建索引，失败后 60s 内不重复重试。"""
    global _STORE, _LAST_FAILURE_AT
    if _STORE is not None and (_STORE.ready or force_rebuild):
        if not force_rebuild:
            return _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = KnowledgeVectorStore()
        elif (not _STORE.ready and not force_rebuild
              and time.time() - _LAST_FAILURE_AT < _RETRY_COOLDOWN_SEC):
            return _STORE
        _STORE.ensure(force_rebuild=force_rebuild)
        if not _STORE.ready:
            _LAST_FAILURE_AT = time.time()
        return _STORE


def is_prewarm_enabled() -> bool:
    """预热开关（配置路由优先，不可用 → 缺省 True 兜底，不崩）。"""
    try:
        return bool(_load_config().get("prewarm", True))
    except Exception as e:  # noqa: BLE001 — L8 配置不可用保留缺省
        logger.warning("is_prewarm_enabled 执行失败: %s", e)
        return True


def peek_knowledge_vector_store() -> Optional[KnowledgeVectorStore]:
    """只读当前单例，**不**触发 ensure/构建；供状态查询入口使用。"""
    return _STORE


def prewarm_knowledge_vector_store() -> bool:
    """后台守护线程预热向量库；幂等，重复触发不重复构建。

    复用既有单例与 `_STORE_LOCK`：预热线程内部走 `get_knowledge_vector_store()`
    完成真实加载/装配；开关关闭或已就绪 → 不启动线程。返回本次是否新启动
    了预热线程。异常仅日志自吞，不阻断服务装配。
    """
    global _PREWARM_STARTED, _PREWARM_THREAD
    if _STORE is not None and _STORE.ready:
        return False
    if not is_prewarm_enabled():
        return False
    with _PREWARM_LOCK:
        if _PREWARM_STARTED:
            return False
        if _STORE is not None and _STORE.ready:
            return False

        def _worker() -> None:
            try:
                get_knowledge_vector_store()
            except Exception as exc:  # noqa: BLE001 — 预热失败不阻断服务
                logger.warning("[P1038-S33] 向量库后台预热失败: %s",
                               type(exc).__name__)

        thread = threading.Thread(
            target=_worker, name="kvstore-prewarm", daemon=True)
        thread.start()
        _PREWARM_THREAD = thread
        _PREWARM_STARTED = True
        logger.info("[P1038-S33] 向量库后台预热线程已启动（不阻塞请求线程）")
        return True


def get_store_state() -> Dict[str, Any]:
    """只读判定向量库阶段，不触发 ensure/构建。

    phase 口径：
      - `not_started`：单例尚未创建（预热未触发或开关关闭）；
      - `building`：预热线程在跑 / 单例已建但未就绪；
      - `ready`：自检通过、可检索；
      - `failed`：单例存在但未就绪且无存活预热线程（失败或冷却中）。
    """
    store = _STORE
    if store is None:
        if not _PREWARM_STARTED:
            phase = "not_started"
        elif _PREWARM_THREAD is not None and _PREWARM_THREAD.is_alive():
            phase = "building"
        else:
            # 预热曾触发但线程已结束、单例仍未建立 → 失败/冷却，诚实降级
            phase = "failed"
        return {"phase": phase, "status": None}
    if store.ready:
        return {"phase": "ready", "status": store.status()}
    alive = _PREWARM_THREAD is not None and _PREWARM_THREAD.is_alive()
    phase = "building" if alive else "failed"
    return {"phase": phase, "status": store.status()}


__all__ = [
    "KnowledgeVectorStore",
    "get_knowledge_vector_store",
    "is_prewarm_enabled",
    "peek_knowledge_vector_store",
    "prewarm_knowledge_vector_store",
    "get_store_state",
]
