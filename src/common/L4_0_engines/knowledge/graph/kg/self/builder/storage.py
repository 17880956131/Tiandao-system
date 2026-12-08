
from __future__ import annotations

# -*- coding: utf-8 -*-
"""知识图谱自构建 - SQLite存储层

KGStorage: SQLite + JSON 混合持久化
"""

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.kg.self.builder_types import KGEntity, KGRelation
from common.L1_0_definitions.constants.path_constants import KNOWLEDGE_DB, KNOWLEDGE_DIR

logger = get_logger("kg_builder")


class KGStorage:
    """SQLite + JSON 混合存储"""

    def __init__(self, db_path: str = None,
                 json_path: str = None):
        self._db_path = os.path.abspath(db_path or str(KNOWLEDGE_DB))
        self._json_path = os.path.abspath(json_path or str(KNOWLEDGE_DIR / "knowledge_graph.json"))
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        self._change_count: int = 0
        self._auto_snapshot_interval: int = 50
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    entity_type TEXT DEFAULT '',
                    attributes TEXT DEFAULT '{}',
                    embedding BLOB,
                    confidence REAL DEFAULT 1.0,
                    created_at REAL,
                    updated_at REAL,
                    source TEXT DEFAULT 'system'
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS relations (
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    source TEXT DEFAULT 'system',
                    timestamp REAL,
                    metadata TEXT DEFAULT '{}',
                    PRIMARY KEY (subject, predicate, object)
                )
            """)
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_subj ON relations(subject)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_obj ON relations(object)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_rel_pred ON relations(predicate)")
            self._conn.commit()

    def add_entity(self, entity: KGEntity) -> bool:
        try:
            emb_blob = None
            if entity.embedding is not None:
                emb_blob = entity.embedding.astype(np.float32).tobytes()
            attrs_json = json.dumps(entity.attributes, ensure_ascii=False)
            with self._lock:
                self._conn.execute(
                    """INSERT OR REPLACE INTO entities
                       (id, name, entity_type, attributes, embedding,
                        confidence, created_at, updated_at, source)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (entity.id, entity.name, entity.entity_type, attrs_json,
                     emb_blob, entity.confidence, entity.created_at,
                     entity.updated_at, entity.source))
                self._conn.commit()
                self._after_write()
            return True
        except Exception as e:
            logger.error("add_entity failed: %s", e)
            return False

    def get_entity(self, entity_id: str) -> Optional[KGEntity]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT * FROM entities WHERE id=?", (entity_id,))
                row = cur.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
            data = dict(zip(cols, row))
            emb = data.get("embedding")
            if emb and isinstance(emb, bytes):
                emb = np.frombuffer(emb, dtype=np.float32)
            attrs = data.get("attributes", "{}")
            if isinstance(attrs, str):
                try:
                    attrs = json.loads(attrs)
                except json.JSONDecodeError as e:
                    logger.warning("get_entity 执行失败: %s", e)
                    attrs = {}
            return KGEntity(
                id=data["id"], name=data["name"],
                entity_type=data.get("entity_type", ""),
                attributes=attrs, embedding=emb,
                confidence=data.get("confidence", 1.0),
                created_at=data.get("created_at", time.time()),
                updated_at=data.get("updated_at", time.time()),
                source=data.get("source", "system"),
            )
        except Exception as e:
            logger.error("get_entity failed: %s", e)
            return None

    def find_entity_by_name(self, name: str) -> Optional[KGEntity]:
        normalized = name.strip().lower()
        candidates = [normalized, normalized.replace(" ", "_")]
        for cid in candidates:
            e = self.get_entity(cid)
            if e is not None:
                return e
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT id FROM entities WHERE LOWER(name)=? LIMIT 1",
                    (normalized,))
                row = cur.fetchone()
            if row:
                return self.get_entity(row[0])
        except Exception as e:
            logger.warning("find_entity_by_name 执行失败: %s", e)
        return None

    def add_relation(self, rel: KGRelation) -> bool:
        try:
            meta_json = json.dumps(rel.metadata, ensure_ascii=False)
            with self._lock:
                self._conn.execute(
                    """INSERT OR REPLACE INTO relations
                       (subject, predicate, object, confidence, source, timestamp, metadata)
                       VALUES (?,?,?,?,?,?,?)""",
                    (rel.subject, rel.predicate, rel.object,
                     rel.confidence, rel.source, rel.timestamp, meta_json))
                self._conn.commit()
                self._after_write()
            return True
        except Exception as e:
            logger.error("add_relation failed: %s", e)
            return False

    def get_relation(self, subject: str, predicate: str,
                     obj: str) -> Optional[KGRelation]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT * FROM relations WHERE subject=? AND predicate=? AND object=?",
                    (subject, predicate, obj))
                row = cur.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
            data = dict(zip(cols, row))
            meta = data.get("metadata", "{}")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError as e:
                    logger.warning("get_relation 执行失败: %s", e)
                    meta = {}
            return KGRelation(
                subject=data["subject"], predicate=data["predicate"],
                object=data["object"], confidence=data["confidence"],
                source=data["source"], timestamp=data["timestamp"],
                metadata=meta,
            )
        except Exception as e:
            logger.error("get_relation failed: %s", e)
            return None

    def get_relations_of(self, entity_id: str) -> List[KGRelation]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT * FROM relations WHERE subject=? OR object=?",
                    (entity_id, entity_id))
                rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
            results = []
            for row in rows:
                data = dict(zip(cols, row))
                results.append(KGRelation.from_dict(data))
            return results
        except Exception as e:
            logger.error("get_relations_of failed: %s", e)
            return []

    def get_all_entities(self, limit: int = 1000) -> List[KGEntity]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT id FROM entities ORDER BY updated_at DESC LIMIT ?",
                    (limit,))
                rows = cur.fetchall()
            results = []
            for (eid,) in rows:
                e = self.get_entity(eid)
                if e:
                    results.append(e)
            return results
        except Exception as e:
            logger.warning("get_all_entities 执行失败: %s", e)
            return []

    def get_all_relations(self, limit: int = 5000) -> List[KGRelation]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT * FROM relations ORDER BY timestamp DESC LIMIT ?",
                    (limit,))
                rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
            return [KGRelation.from_dict(dict(zip(cols, r))) for r in rows]
        except Exception as e:
            logger.warning("get_all_relations 执行失败: %s", e)
            return []

    def entity_count(self) -> int:
        try:
            with self._lock:
                cur = self._conn.execute("SELECT COUNT(*) FROM entities")
                return cur.fetchone()[0]
        except Exception as e:
            logger.warning("entity_count 执行失败: %s", e)
            return 0

    def relation_count(self) -> int:
        try:
            with self._lock:
                cur = self._conn.execute("SELECT COUNT(*) FROM relations")
                return cur.fetchone()[0]
        except Exception as e:
            logger.warning("relation_count 执行失败: %s", e)
            return 0

    def export_to_json(self, path: Optional[str] = None) -> str:
        path = path or self._json_path
        entities = self.get_all_entities()
        relations = self.get_all_relations()
        data = {
            "entities": {e.id: e.to_dict() for e in entities},
            "relations": [r.to_dict() for r in relations],
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "entity_count": len(entities),
            "relation_count": len(relations),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        return path

    def import_from_json(self, path: Optional[str] = None) -> int:
        path = path or self._json_path
        if not os.path.exists(path):
            return 0
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        for eid, edata in data.get("entities", {}).items():
            entity = KGEntity.from_dict(eid, edata)
            if self.add_entity(entity):
                count += 1
        for rdata in data.get("relations", []):
            rel = KGRelation.from_dict(rdata)
            self.add_relation(rel)
        return count

    def _after_write(self) -> None:
        self._change_count += 1
        if self._change_count % self._auto_snapshot_interval == 0:
            try:
                self.export_to_json()
                logger.debug("KG auto-snapshot: %d entities, %d relations",
                             self.entity_count(), self.relation_count())
            except Exception as e:
                logger.warning("_after_write 执行失败: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "entities": self.entity_count(),
            "relations": self.relation_count(),
            "db_path": self._db_path,
            "json_path": self._json_path,
            "changes": self._change_count,
        }

    def close(self) -> None:
        if self._conn:
            self.export_to_json()
            self._conn.close()
            self._conn = None
