from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
import numpy as np
import json
import time
import os
import sqlite3
import threading
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L3_0_base import BaseModule

from common.L1_0_definitions.constants.path_constants import resolve_rel


class SliceType(Enum):
    AUTO = "auto"
    MANUAL = "manual"
    PHASE_TRANSITION = "phase_transition"
    MATURITY = "maturity"
    CONCEPT_START = "concept_start"
    ERROR_CONTEXT = "error_context"
    PERIODIC = "periodic"
    COMPOSITE = "composite"
    WEB_LEARNING = "web_learning"


@dataclass
class FeatureSlice:
    slice_id: str
    slice_type: SliceType = SliceType.AUTO
    start_time: float = 0.0
    end_time: float = 0.0
    ts_start_jdn: float = 0.0
    ts_end_jdn: float = 0.0

    feature_integral: Optional[np.ndarray] = None
    feature_integral_weighted: Optional[np.ndarray] = None
    feature_avg: Optional[np.ndarray] = None
    integ_norm: float = 0.0
    energy_profile: float = 0.0

    gradient_norm: float = 0.0
    gradient_phase: str = "unknown"
    learning_rate: float = 0.01
    momentum: float = 0.9
    overlay_alpha: float = 0.3

    current_dim: int = 512
    effective_dim: int = 0
    explained_variance: float = 0.0
    eigenvalue_spectrum: Optional[np.ndarray] = None

    dominant_freq: Optional[Tuple[float, float]] = None
    key_concepts: List[str] = field(default_factory=list)
    kg_snapshot_id: Optional[str] = None
    weight_snapshot_id: Optional[str] = None
    dim_importance_snapshot: Optional[np.ndarray] = None
    dim_energy_snapshot: Optional[np.ndarray] = None

    maturity_score: float = 0.0
    adaptation_signal: float = 0.0
    curvature_estimate: float = 0.0

    label: str = ""
    tags: List[str] = field(default_factory=list)
    parent_slice_id: Optional[str] = None
    composition_source_ids: List[str] = field(default_factory=list)

    min_know_time: float = 0.0
    max_know_time: float = 0.0
    min_pub_time: float = 0.0
    max_pub_time: float = 0.0

    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    data: 'Any' = None
    feature_name: 'Any' = None
    timestamp: 'Any' = None

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()

    def to_serializable(self) -> Dict[str, Any]:
        d = {}
        for f_name in [
            "slice_id", "slice_type", "start_time", "end_time",
            "ts_start_jdn", "ts_end_jdn", "integ_norm", "energy_profile",
            "gradient_norm", "gradient_phase", "learning_rate", "momentum",
            "overlay_alpha", "current_dim", "effective_dim",
            "explained_variance", "dominant_freq", "key_concepts",
            "kg_snapshot_id", "weight_snapshot_id", "maturity_score",
            "adaptation_signal", "curvature_estimate", "label", "tags",
            "parent_slice_id", "composition_source_ids",
            "min_know_time", "max_know_time", "min_pub_time", "max_pub_time",
            "metadata",
            "created_at",
        ]:
            v = getattr(self, f_name, None)
            if isinstance(v, Enum):
                v = v.value
            d[f_name] = v
        return d

    @classmethod
    def from_serializable(
        cls, data: Dict[str, Any],
        feature_integral: Optional[np.ndarray] = None,
        feature_integral_weighted: Optional[np.ndarray] = None,
        feature_avg: Optional[np.ndarray] = None,
        eigenvalue_spectrum: Optional[np.ndarray] = None,
        dim_importance_snapshot: Optional[np.ndarray] = None,
        dim_energy_snapshot: Optional[np.ndarray] = None,
    ) -> "FeatureSlice":
        st = data.get("slice_type", "auto")
        if isinstance(st, str):
            st = SliceType(st)
        return cls(
            slice_id=data["slice_id"],
            slice_type=st,
            start_time=data.get("start_time", 0.0),
            end_time=data.get("end_time", 0.0),
            ts_start_jdn=data.get("ts_start_jdn", 0.0),
            ts_end_jdn=data.get("ts_end_jdn", 0.0),
            feature_integral=feature_integral,
            feature_integral_weighted=feature_integral_weighted,
            feature_avg=feature_avg,
            integ_norm=data.get("integ_norm", 0.0),
            energy_profile=data.get("energy_profile", 0.0),
            gradient_norm=data.get("gradient_norm", 0.0),
            gradient_phase=data.get("gradient_phase", "unknown"),
            learning_rate=data.get("learning_rate", 0.01),
            momentum=data.get("momentum", 0.9),
            overlay_alpha=data.get("overlay_alpha", 0.3),
            current_dim=data.get("current_dim", 512),
            effective_dim=data.get("effective_dim", 0),
            explained_variance=data.get("explained_variance", 0.0),
            eigenvalue_spectrum=eigenvalue_spectrum,
            dominant_freq=data.get("dominant_freq"),
            key_concepts=data.get("key_concepts", []),
            kg_snapshot_id=data.get("kg_snapshot_id"),
            weight_snapshot_id=data.get("weight_snapshot_id"),
            dim_importance_snapshot=dim_importance_snapshot,
            dim_energy_snapshot=dim_energy_snapshot,
            maturity_score=data.get("maturity_score", 0.0),
            adaptation_signal=data.get("adaptation_signal", 0.0),
            curvature_estimate=data.get("curvature_estimate", 0.0),
            label=data.get("label", ""),
            tags=data.get("tags", []),
            parent_slice_id=data.get("parent_slice_id"),
            composition_source_ids=data.get("composition_source_ids", []),
            min_know_time=data.get("min_know_time", 0.0),
            max_know_time=data.get("max_know_time", 0.0),
            min_pub_time=data.get("min_pub_time", 0.0),
            max_pub_time=data.get("max_pub_time", 0.0),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", 0.0),
        )

    def age_seconds(self) -> float:
        return time.time() - self.created_at

    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


class SliceStorage(BaseModule):
    """
    切片存储引擎

    SQLite 存储元数据索引 + 文件系统存储向量二进制
    支持按时间、概念、能量范围、相位等多维度检索
    """

    def __init__(self, data_dir: str = None):
        super().__init__(name='SliceStorage')
        if data_dir is None:
            data_dir = resolve_rel("feature_slices", "data/slices")
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self._db_path = os.path.join(data_dir, "slice_index.db")
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS slices (
                    slice_id TEXT PRIMARY KEY,
                    slice_type TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    ts_start_jdn REAL DEFAULT 0,
                    ts_end_jdn REAL DEFAULT 0,
                    integ_norm REAL DEFAULT 0,
                    energy_profile REAL DEFAULT 0,
                    gradient_norm REAL DEFAULT 0,
                    gradient_phase TEXT DEFAULT 'unknown',
                    learning_rate REAL DEFAULT 0.01,
                    momentum REAL DEFAULT 0.9,
                    overlay_alpha REAL DEFAULT 0.3,
                    current_dim INTEGER DEFAULT 512,
                    effective_dim INTEGER DEFAULT 0,
                    explained_variance REAL DEFAULT 0,
                    maturity_score REAL DEFAULT 0,
                    adaptation_signal REAL DEFAULT 0,
                    curvature_estimate REAL DEFAULT 0,
                    dominant_freq TEXT,
                    key_concepts TEXT,
                    kg_snapshot_id TEXT,
                    weight_snapshot_id TEXT,
                    label TEXT DEFAULT '',
                    tags TEXT DEFAULT '[]',
                    parent_slice_id TEXT,
                    composition_source_ids TEXT DEFAULT '[]',
                    min_know_time REAL DEFAULT 0,
                    max_know_time REAL DEFAULT 0,
                    min_pub_time REAL DEFAULT 0,
                    max_pub_time REAL DEFAULT 0,
                    metadata TEXT DEFAULT '{}',
                    created_at REAL NOT NULL,
                    vector_file TEXT DEFAULT ''
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_slice_time
                ON slices(start_time, end_time)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_slice_type
                ON slices(slice_type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_slice_concepts
                ON slices(key_concepts)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_slice_created
                ON slices(created_at)
            """)
            conn.commit()
            conn.close()

    def _vector_file_path(self, slice_id: str) -> str:
        return os.path.join(self.data_dir, f"{slice_id}_vectors.npz")

    def save(self, slc: FeatureSlice) -> bool:
        with self._lock:
            try:
                row = slc.to_serializable()
                row["slice_type"] = row["slice_type"]
                row["dominant_freq"] = (
                    json.dumps(list(row["dominant_freq"]))
                    if row["dominant_freq"] else None
                )
                row["key_concepts"] = json.dumps(row["key_concepts"], ensure_ascii=False)
                row["tags"] = json.dumps(row["tags"], ensure_ascii=False)
                row["composition_source_ids"] = json.dumps(row["composition_source_ids"])
                row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)

                vector_file = self._vector_file_path(slc.slice_id)
                vectors = {}
                if slc.feature_integral is not None:
                    vectors["feature_integral"] = slc.feature_integral.astype(np.float32)
                if slc.feature_integral_weighted is not None:
                    vectors["feature_integral_weighted"] = slc.feature_integral_weighted.astype(np.float32)
                if slc.feature_avg is not None:
                    vectors["feature_avg"] = slc.feature_avg.astype(np.float32)
                if slc.eigenvalue_spectrum is not None:
                    vectors["eigenvalue_spectrum"] = slc.eigenvalue_spectrum.astype(np.float32)
                if slc.dim_importance_snapshot is not None:
                    vectors["dim_importance_snapshot"] = slc.dim_importance_snapshot.astype(np.float32)
                if slc.dim_energy_snapshot is not None:
                    vectors["dim_energy_snapshot"] = slc.dim_energy_snapshot.astype(np.float32)
                if vectors:
                    np.savez_compressed(vector_file, **vectors)
                row["vector_file"] = vector_file if vectors else ""

                conn = sqlite3.connect(self._db_path)
                placeholders = ", ".join(["?"] * len(row))
                cols = ", ".join(row.keys())
                conn.execute(
                    f"INSERT OR REPLACE INTO slices ({cols}) VALUES ({placeholders})",
                    list(row.values())
                )
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                self.logger.error("保存切片失败: %s", e)
                return False

    def load(self, slice_id: str) -> Optional[FeatureSlice]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT * FROM slices WHERE slice_id = ?", (slice_id,)
                )
                row = cursor.fetchone()
                conn.close()
                if row is None:
                    return None

                data = dict(row)
                vectors = {}
                vector_file = data.pop("vector_file", "")
                if vector_file and os.path.exists(vector_file):
                    loaded = np.load(vector_file, allow_pickle=False)
                    for key in loaded.files:
                        vectors[key] = loaded[key]

                if data.get("dominant_freq"):
                    data["dominant_freq"] = tuple(json.loads(data["dominant_freq"]))
                else:
                    data["dominant_freq"] = None
                data["key_concepts"] = json.loads(data.get("key_concepts", "[]"))
                data["tags"] = json.loads(data.get("tags", "[]"))
                data["composition_source_ids"] = json.loads(
                    data.get("composition_source_ids", "[]")
                )
                data["metadata"] = json.loads(data.get("metadata", "{}"))

                return FeatureSlice.from_serializable(
                    data,
                    feature_integral=vectors.get("feature_integral"),
                    feature_integral_weighted=vectors.get("feature_integral_weighted"),
                    feature_avg=vectors.get("feature_avg"),
                    eigenvalue_spectrum=vectors.get("eigenvalue_spectrum"),
                    dim_importance_snapshot=vectors.get("dim_importance_snapshot"),
                    dim_energy_snapshot=vectors.get("dim_energy_snapshot"),
                )
            except Exception as e:
                self.logger.error("加载切片失败: %s", e)
                return None

    def delete(self, slice_id: str) -> bool:
        with self._lock:
            try:
                vector_file = self._vector_file_path(slice_id)
                if os.path.exists(vector_file):
                    os.remove(vector_file)
                conn = sqlite3.connect(self._db_path)
                conn.execute("DELETE FROM slices WHERE slice_id = ?", (slice_id,))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                self.logger.error("删除切片失败: %s", e)
                return False

    def search(
        self,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        slice_type: Optional[SliceType] = None,
        concepts: Optional[List[str]] = None,
        min_maturity: Optional[float] = None,
        max_maturity: Optional[float] = None,
        min_energy: Optional[float] = None,
        gradient_phase: Optional[str] = None,
        label_contains: Optional[str] = None,
        tag: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[FeatureSlice]:
        with self._lock:
            try:
                conditions = []
                params = []

                if time_start is not None:
                    conditions.append("end_time >= ?")
                    params.append(time_start)
                if time_end is not None:
                    conditions.append("start_time <= ?")
                    params.append(time_end)
                if slice_type is not None:
                    conditions.append("slice_type = ?")
                    params.append(slice_type.value)
                if min_maturity is not None:
                    conditions.append("maturity_score >= ?")
                    params.append(min_maturity)
                if max_maturity is not None:
                    conditions.append("maturity_score <= ?")
                    params.append(max_maturity)
                if min_energy is not None:
                    conditions.append("energy_profile >= ?")
                    params.append(min_energy)
                if gradient_phase is not None:
                    conditions.append("gradient_phase = ?")
                    params.append(gradient_phase)
                if label_contains is not None:
                    conditions.append("label LIKE ?")
                    params.append(f"%{label_contains}%")
                if tag is not None:
                    conditions.append("tags LIKE ?")
                    params.append(f"%{tag}%")
                if concepts:
                    concept_clauses = []
                    for c in concepts:
                        concept_clauses.append("key_concepts LIKE ?")
                        params.append(f"%{c}%")
                    conditions.append("(" + " OR ".join(concept_clauses) + ")")

                where = " WHERE " + " AND ".join(conditions) if conditions else ""
                query = f"SELECT slice_id FROM slices{where} ORDER BY start_time DESC LIMIT ? OFFSET ?"
                params.extend([limit, offset])

                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(query, params)
                ids = [row["slice_id"] for row in cursor.fetchall()]
                conn.close()

                return [self.load(sid) for sid in ids if self.load(sid) is not None]
            except Exception as e:
                self.logger.error("搜索切片失败: %s", e)
                return []

    def get_recent(self, n: int = 10, slice_type: Optional[SliceType] = None) -> List[FeatureSlice]:
        with self._lock:
            try:
                if slice_type:
                    query = "SELECT slice_id FROM slices WHERE slice_type = ? ORDER BY created_at DESC LIMIT ?"
                    params = [slice_type.value, n]
                else:
                    query = "SELECT slice_id FROM slices ORDER BY created_at DESC LIMIT ?"
                    params = [n]
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(query, params)
                ids = [row["slice_id"] for row in cursor.fetchall()]
                conn.close()
                return [self.load(sid) for sid in ids if self.load(sid) is not None]
            except Exception as e:
                self.logger.error("获取最近切片失败: %s", e)
                return []

    def count(self) -> int:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                cursor = conn.execute("SELECT COUNT(*) FROM slices")
                count = cursor.fetchone()[0]
                conn.close()
                return count
            except Exception:
                return 0

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                stats = {}
                cursor = conn.execute("SELECT COUNT(*) as cnt, MIN(start_time) as t0, MAX(end_time) as t1 FROM slices")
                row = cursor.fetchone()
                stats["total"] = row["cnt"]
                stats["time_span_start"] = row["t0"]
                stats["time_span_end"] = row["t1"]

                cursor = conn.execute(
                    "SELECT slice_type, COUNT(*) as cnt FROM slices GROUP BY slice_type"
                )
                stats["by_type"] = {r["slice_type"]: r["cnt"] for r in cursor.fetchall()}

                cursor = conn.execute(
                    "SELECT AVG(integ_norm) as avg_norm, AVG(maturity_score) as avg_mat FROM slices"
                )
                row = cursor.fetchone()
                stats["avg_integ_norm"] = row["avg_norm"]
                stats["avg_maturity"] = row["avg_mat"]
                conn.close()
                return stats
            except Exception as e:
                self.logger.error("获取统计信息失败: %s", e)
                return {"error": str(e)}


__all__ = [
    "SliceType",
    "FeatureSlice",
    "SliceStorage",
]
