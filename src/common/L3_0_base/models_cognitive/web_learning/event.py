# -*- coding: utf-8 -*-
import numpy as np
import json
import time
import os
import sqlite3
import threading
import uuid
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L1_0_definitions.constants.path_constants import resolve_rel
from common.L3_0_base import BaseModule


class WebLearningStatus(Enum):
    PENDING = "pending"
    REASONING = "reasoning"        # 先推理：内部生成假设理解
    FETCHING = "fetching"          # 再联网：验证推理结果
    EXTRACTED = "extracted"
    COMPARED = "compared"          # 对比：推理 vs 联网结果差异分析
    INJECTED = "injected"
    CONSOLIDATED = "consolidated"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    FAILED = "failed"
    # 推理置信度足够高，跳过联网
    REASONING_SUFFICIENT = "reasoning_sufficient"


class KnowledgeSource(Enum):
    WIKIPEDIA = "wikipedia"
    SEARCH_ENGINE = "search_engine"
    ACADEMIC = "academic"
    NEWS = "news"
    FORUM = "forum"
    API = "api"
    VISION_RECOGNITION = "vision_recognition"
    USER_FEEDBACK = "user_feedback"
    UNKNOWN = "unknown"


@dataclass
class KnowledgeTriple:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.5
    source_url: str = ""
    evidence_text: str = ""
    triple_id: Optional[str] = None
    know_time: float = 0.0
    pub_time: float = 0.0
    learn_time: float = 0.0

    def __post_init__(self):
        if self.triple_id is None:
            self.triple_id = f"triple_{uuid.uuid4().hex[:12]}"
        if self.learn_time == 0.0:
            self.learn_time = time.time()
        if self.pub_time == 0.0:
            self.pub_time = self.learn_time
        if self.know_time == 0.0:
            self.know_time = self.learn_time


@dataclass
class WebLearningEvent:
    event_id: str
    query_text: str
    query_timestamp: float = 0.0

    status: WebLearningStatus = WebLearningStatus.PENDING
    trigger_reason: str = ""

    search_urls: List[str] = field(default_factory=list)
    raw_response_summary: str = ""
    response_length: int = 0
    fetch_duration_ms: float = 0.0

    extracted_triples: List[Dict[str, Any]] = field(default_factory=list)
    triple_count: int = 0

    new_concepts: List[str] = field(default_factory=list)
    affected_concepts: List[str] = field(default_factory=list)
    new_concept_embeddings: Optional[Dict[str, np.ndarray]] = None

    kg_nodes_added: int = 0
    kg_edges_added: int = 0
    kg_nodes_modified: int = 0

    injection_timestamp: float = 0.0

    feature_slice_id: Optional[str] = None
    weight_snapshot_id: Optional[str] = None
    slice_aligned: bool = False

    confidence_initial: float = 0.3
    confidence_current: float = 0.3

    # ── 推理优先机制字段 ──
    reasoning_hypothesis: str = ""           # 内部推理生成的假设理解
    reasoning_confidence: float = 0.0        # 推理置信度 (0~1)
    reasoning_triples: List[Dict[str, Any]] = field(default_factory=list)  # 推理生成的预测三元组
    reasoning_source: str = ""               # 推理来源 (kg_analogy/semantic_similarity/causal_inference)
    web_verified: bool = False               # 是否经过联网验证
    verification_match_score: float = 0.0    # 推理与联网结果的匹配度 (0~1)
    learning_gain: float = 0.0               # 从差异中学到的信息量
    skipped_web: bool = False                # 是否跳过了联网 (推理置信度足够)

    correction_history: List[Dict[str, Any]] = field(default_factory=list)
    source_type: KnowledgeSource = KnowledgeSource.UNKNOWN

    label: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    result_pub_time: float = 0.0
    extracted_know_time_min: float = 0.0
    extracted_know_time_max: float = 0.0

    def __post_init__(self):
        if self.query_timestamp == 0.0:
            self.query_timestamp = time.time()
        if self.created_at == 0.0:
            self.created_at = time.time()
        if not self.event_id:
            self.event_id = f"web_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
        self.triple_count = len(self.extracted_triples)

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "query_text": self.query_text,
            "query_timestamp": self.query_timestamp,
            "status": self.status.value,
            "trigger_reason": self.trigger_reason,
            "search_urls": json.dumps(self.search_urls, ensure_ascii=False),
            "raw_response_summary": self.raw_response_summary[:500],
            "response_length": self.response_length,
            "fetch_duration_ms": self.fetch_duration_ms,
            "extracted_triples": json.dumps(self.extracted_triples, ensure_ascii=False),
            "triple_count": self.triple_count,
            "new_concepts": json.dumps(self.new_concepts, ensure_ascii=False),
            "affected_concepts": json.dumps(self.affected_concepts, ensure_ascii=False),
            "kg_nodes_added": self.kg_nodes_added,
            "kg_edges_added": self.kg_edges_added,
            "kg_nodes_modified": self.kg_nodes_modified,
            "injection_timestamp": self.injection_timestamp,
            "feature_slice_id": self.feature_slice_id,
            "weight_snapshot_id": self.weight_snapshot_id,
            "slice_aligned": self.slice_aligned,
            "confidence_initial": self.confidence_initial,
            "confidence_current": self.confidence_current,
            "reasoning_hypothesis": self.reasoning_hypothesis[:500],
            "reasoning_confidence": self.reasoning_confidence,
            "reasoning_triples": json.dumps(self.reasoning_triples, ensure_ascii=False),
            "reasoning_source": self.reasoning_source,
            "web_verified": self.web_verified,
            "verification_match_score": self.verification_match_score,
            "learning_gain": self.learning_gain,
            "skipped_web": self.skipped_web,
            "correction_history": json.dumps(self.correction_history, ensure_ascii=False),
            "source_type": self.source_type.value,
            "label": self.label,
            "tags": json.dumps(self.tags, ensure_ascii=False),
            "metadata": json.dumps(self.metadata, ensure_ascii=False),
            "created_at": self.created_at,
            "result_pub_time": self.result_pub_time,
            "extracted_know_time_min": self.extracted_know_time_min,
            "extracted_know_time_max": self.extracted_know_time_max,
        }

    @classmethod
    def from_serializable(cls, data: Dict[str, Any]) -> "WebLearningEvent":
        status = WebLearningStatus(data.get("status", "pending"))
        source = KnowledgeSource(data.get("source_type", "unknown"))

        search_urls = json.loads(data.get("search_urls", "[]"))
        extracted_triples = json.loads(data.get("extracted_triples", "[]"))
        new_concepts = json.loads(data.get("new_concepts", "[]"))
        affected_concepts = json.loads(data.get("affected_concepts", "[]"))
        correction_history = json.loads(data.get("correction_history", "[]"))
        tags = json.loads(data.get("tags", "[]"))
        metadata = json.loads(data.get("metadata", "{}"))
        reasoning_triples = json.loads(data.get("reasoning_triples", "[]"))

        return cls(
            event_id=data["event_id"],
            query_text=data["query_text"],
            query_timestamp=data.get("query_timestamp", 0.0),
            status=status,
            trigger_reason=data.get("trigger_reason", ""),
            search_urls=search_urls,
            raw_response_summary=data.get("raw_response_summary", ""),
            response_length=data.get("response_length", 0),
            fetch_duration_ms=data.get("fetch_duration_ms", 0.0),
            extracted_triples=extracted_triples,
            triple_count=data.get("triple_count", 0),
            new_concepts=new_concepts,
            affected_concepts=affected_concepts,
            kg_nodes_added=data.get("kg_nodes_added", 0),
            kg_edges_added=data.get("kg_edges_added", 0),
            kg_nodes_modified=data.get("kg_nodes_modified", 0),
            injection_timestamp=data.get("injection_timestamp", 0.0),
            feature_slice_id=data.get("feature_slice_id"),
            weight_snapshot_id=data.get("weight_snapshot_id"),
            slice_aligned=data.get("slice_aligned", False),
            confidence_initial=data.get("confidence_initial", 0.3),
            confidence_current=data.get("confidence_current", 0.3),
            reasoning_hypothesis=data.get("reasoning_hypothesis", ""),
            reasoning_confidence=data.get("reasoning_confidence", 0.0),
            reasoning_triples=reasoning_triples,
            reasoning_source=data.get("reasoning_source", ""),
            web_verified=data.get("web_verified", False),
            verification_match_score=data.get("verification_match_score", 0.0),
            learning_gain=data.get("learning_gain", 0.0),
            skipped_web=data.get("skipped_web", False),
            correction_history=correction_history,
            source_type=source,
            label=data.get("label", ""),
            tags=tags,
            metadata=metadata,
            created_at=data.get("created_at", 0.0),
            result_pub_time=data.get("result_pub_time", 0.0),
            extracted_know_time_min=data.get("extracted_know_time_min", 0.0),
            extracted_know_time_max=data.get("extracted_know_time_max", 0.0),
        )


class WebLearningStorage(BaseModule):
    """
    联网学习事件存储

    每个联网查询是一个 WebLearningEvent，
    与 FeatureSlice 和 WeightSnapshot 在同一时间轴上对齐。
    """

    def __init__(self, data_dir: str = None):
        super().__init__(name='WebLearningStorage')
        if data_dir is None:
            data_dir = resolve_rel("web_learning", "data/web_learning")
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self._db_path = os.path.join(data_dir, "web_events.db")
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS web_events (
                    event_id TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    query_timestamp REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    trigger_reason TEXT DEFAULT '',
                    search_urls TEXT DEFAULT '[]',
                    raw_response_summary TEXT DEFAULT '',
                    response_length INTEGER DEFAULT 0,
                    fetch_duration_ms REAL DEFAULT 0,
                    extracted_triples TEXT DEFAULT '[]',
                    triple_count INTEGER DEFAULT 0,
                    new_concepts TEXT DEFAULT '[]',
                    affected_concepts TEXT DEFAULT '[]',
                    kg_nodes_added INTEGER DEFAULT 0,
                    kg_edges_added INTEGER DEFAULT 0,
                    kg_nodes_modified INTEGER DEFAULT 0,
                    injection_timestamp REAL DEFAULT 0,
                    feature_slice_id TEXT,
                    weight_snapshot_id TEXT,
                    slice_aligned INTEGER DEFAULT 0,
                    confidence_initial REAL DEFAULT 0.3,
                    confidence_current REAL DEFAULT 0.3,
                    correction_history TEXT DEFAULT '[]',
                    source_type TEXT DEFAULT 'unknown',
                    label TEXT DEFAULT '',
                    tags TEXT DEFAULT '[]',
                    metadata TEXT DEFAULT '{}',
                    created_at REAL NOT NULL,
                    result_pub_time REAL DEFAULT 0,
                    extracted_know_time_min REAL DEFAULT 0,
                    extracted_know_time_max REAL DEFAULT 0
                )
            """)
            # 推理优先机制新字段 (向后兼容: ALTER TABLE ADD COLUMN)
            reasoning_cols = [
                ("reasoning_hypothesis", "TEXT DEFAULT ''"),
                ("reasoning_confidence", "REAL DEFAULT 0"),
                ("reasoning_triples", "TEXT DEFAULT '[]'"),
                ("reasoning_source", "TEXT DEFAULT ''"),
                ("web_verified", "INTEGER DEFAULT 0"),
                ("verification_match_score", "REAL DEFAULT 0"),
                ("learning_gain", "REAL DEFAULT 0"),
                ("skipped_web", "INTEGER DEFAULT 0"),
            ]
            existing = {r[1] for r in conn.execute("PRAGMA table_info(web_events)").fetchall()}
            # 安全审计：列名显式白名单（仅允许 reasoning_cols 中登记的列），防注入
            _reasoning_col_whitelist = {name for name, _ in reasoning_cols}
            for col_name, col_def in reasoning_cols:
                if col_name not in existing:
                    if col_name not in _reasoning_col_whitelist:
                        raise ValueError(
                            f"拒绝 ALTER TABLE 未白名单列名: {col_name!r}"
                        )
                    conn.execute(f"ALTER TABLE web_events ADD COLUMN {col_name} {col_def}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_web_time ON web_events(query_timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_web_status ON web_events(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_web_slice ON web_events(feature_slice_id)"
            )
            conn.commit()
            conn.close()

    def save(self, event: WebLearningEvent) -> bool:
        with self._lock:
            try:
                row = event.to_serializable()
                conn = sqlite3.connect(self._db_path)
                cols = ", ".join(row.keys())
                placeholders = ", ".join(["?"] * len(row))
                conn.execute(
                    f"INSERT OR REPLACE INTO web_events ({cols}) VALUES ({placeholders})",
                    list(row.values()),
                )
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                self.logger.error("保存联网事件失败: %s", e)
                return False

    def load(self, event_id: str) -> Optional[WebLearningEvent]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT * FROM web_events WHERE event_id = ?", (event_id,)
                )
                row = cursor.fetchone()
                conn.close()
                if row is None:
                    return None
                return WebLearningEvent.from_serializable(dict(row))
            except Exception as e:
                self.logger.error("加载联网事件失败: %s", e)
                return None

    def search(
        self,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        concept: Optional[str] = None,
        status: Optional[WebLearningStatus] = None,
        min_confidence: Optional[float] = None,
        limit: int = 100,
    ) -> List[WebLearningEvent]:
        with self._lock:
            try:
                conditions = []
                params = []
                if time_start is not None:
                    conditions.append("query_timestamp >= ?")
                    params.append(time_start)
                if time_end is not None:
                    conditions.append("query_timestamp <= ?")
                    params.append(time_end)
                if status is not None:
                    conditions.append("status = ?")
                    params.append(status.value)
                if min_confidence is not None:
                    conditions.append("confidence_current >= ?")
                    params.append(min_confidence)
                if concept is not None:
                    conditions.append(
                        "(new_concepts LIKE ? OR affected_concepts LIKE ?)"
                    )
                    params.extend([f"%{concept}%", f"%{concept}%"])

                where = " WHERE " + " AND ".join(conditions) if conditions else ""
                query = f"SELECT event_id FROM web_events{where} ORDER BY query_timestamp DESC LIMIT ?"
                params.append(limit)

                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(query, params)
                ids = [row["event_id"] for row in cursor.fetchall()]
                conn.close()

                return [self.load(eid) for eid in ids if self.load(eid) is not None]
            except Exception as e:
                self.logger.error("搜索联网事件失败: %s", e)
                return []

    def get_recent(self, n: int = 10) -> List[WebLearningEvent]:
        return self.search(limit=n)

    def get_events_by_slice(self, slice_id: str) -> List[WebLearningEvent]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT event_id FROM web_events WHERE feature_slice_id = ?",
                    (slice_id,),
                )
                ids = [row["event_id"] for row in cursor.fetchall()]
                conn.close()
                return [self.load(eid) for eid in ids if self.load(eid) is not None]
            except Exception as e:
                self.logger.error("按切片查询事件失败: %s", e)
                return []

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row

                cursor = conn.execute("SELECT COUNT(*) as cnt FROM web_events")
                total = cursor.fetchone()["cnt"]

                cursor = conn.execute(
                    "SELECT status, COUNT(*) as cnt FROM web_events GROUP BY status"
                )
                by_status = {row["status"]: row["cnt"] for row in cursor.fetchall()}

                cursor = conn.execute(
                    "SELECT source_type, COUNT(*) as cnt FROM web_events GROUP BY source_type"
                )
                by_source = {row["source_type"]: row["cnt"] for row in cursor.fetchall()}

                cursor = conn.execute(
                    "SELECT SUM(triple_count) as total_triples, AVG(confidence_current) as avg_conf FROM web_events"
                )
                row = cursor.fetchone()

                cursor = conn.execute(
                    "SELECT MIN(query_timestamp) as t0, MAX(query_timestamp) as t1 FROM web_events"
                )
                tr = cursor.fetchone()
                conn.close()

                return {
                    "total_events": total,
                    "by_status": by_status,
                    "by_source": by_source,
                    "total_triples": row["total_triples"] or 0,
                    "avg_confidence": round(row["avg_conf"] or 0, 4),
                    "time_span_start": tr["t0"],
                    "time_span_end": tr["t1"],
                }
            except Exception as e:
                self.logger.error("统计失败: %s", e)
                return {"error": str(e)}

    def delete(self, event_id: str) -> bool:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.execute("DELETE FROM web_events WHERE event_id = ?", (event_id,))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                self.logger.error("删除事件失败: %s", e)
                return False


__all__ = [
    "WebLearningStatus",
    "KnowledgeSource",
    "KnowledgeTriple",
    "WebLearningEvent",
    "WebLearningStorage",
]
