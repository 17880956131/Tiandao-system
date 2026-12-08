# -*- coding: utf-8 -*-
"""天书系统 — 图数据库存储接口

SQLite为底层的轻量图存储: 实体表 + 关系表 + 索引 + 快照
"""

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("tianshu.storage")

# 项目根目录（src/systems/tianshu/storage.py → 上溯 3 层到仓库根）
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


from common.L3_0_base import BaseModule
class GraphStorage(BaseModule):
    """图数据库 — SQLite实体/关系持久化 + JSON快照"""

    _tiandao_meta = {
        "name": "graph_storage",
        "brain_region": "hippocampus_long_term",
        "brain_function": "海马长时记忆 — 图数据库持久化",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "get_relations_of",
        "description": "SQLite为底层的轻量图存储",
    }

    def __init__(self, db_path: str = "data/tianshu/graph.db",
                  json_path: str = "data/tianshu/graph_snapshot.json"):

        def _resolve(p: str) -> str:
            # 相对路径一律解析到项目根目录，避免因 CWD 落在 src/ 而污染源码仓
            return str(p) if os.path.isabs(p) else str(_PROJECT_ROOT / p)

        self._db_path = _resolve(db_path)
        self._json_path = _resolve(json_path)
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        self._change_count: int = 0
        self._auto_snapshot_interval: int = 100
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    entity_type TEXT DEFAULT '',
                    attributes TEXT DEFAULT '{}',
                    confidence REAL DEFAULT 1.0,
                    source TEXT DEFAULT 'system',
                    created_at REAL, updated_at REAL
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS relations (
                    subject TEXT NOT NULL, predicate TEXT NOT NULL,
                    object TEXT NOT NULL, confidence REAL DEFAULT 1.0,
                    source TEXT DEFAULT 'system', timestamp REAL,
                    metadata TEXT DEFAULT '{}',
                    PRIMARY KEY (subject, predicate, object)
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rel_subj ON relations(subject)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rel_obj ON relations(object)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rel_pred ON relations(predicate)")
            self._conn.commit()

    def add_entity(self, entity_id: str, name: str, entity_type: str = "",
                    attributes: Optional[Dict[str, Any]] = None,
                    confidence: float = 1.0, source: str = "system") -> bool:
        try:
            now = time.time()
            attrs_json = json.dumps(attributes or {}, ensure_ascii=False)
            with self._lock:
                self._conn.execute(
                    """INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?)""",
                    (entity_id, name, entity_type, attrs_json, confidence,
                     source, now, now))
                self._conn.commit()
                self._after_write()
            return True
        except Exception as e:
            logger.error("add_entity(%s): %s", entity_id, e)
            return False

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT * FROM entities WHERE id=?", (entity_id,))
                row = cur.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
            data = dict(zip(cols, row))
            if isinstance(data.get("attributes"), str):
                try:
                    data["attributes"] = json.loads(data["attributes"])
                except json.JSONDecodeError:
                    data["attributes"] = {}
            return data
        except Exception as e:
            logger.error("get_entity: %s", e)
            return None

    def find_entity_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        normalized = name.strip().lower()
        candidates = [normalized, normalized.replace(" ", "_")]
        for cid in candidates:
            e = self.get_entity(cid)
            if e is not None:
                return e
        return None

    def add_relation(self, subject: str, predicate: str, obj: str,
                      confidence: float = 1.0, source: str = "system",
                      metadata: Optional[Dict[str, Any]] = None) -> bool:
        try:
            meta = json.dumps(metadata or {}, ensure_ascii=False)
            with self._lock:
                self._conn.execute(
                    """INSERT OR REPLACE INTO relations VALUES (?,?,?,?,?,?,?)""",
                    (subject, predicate, obj, confidence, source,
                     time.time(), meta))
                self._conn.commit()
                self._after_write()
            return True
        except Exception as e:
            logger.error("add_relation: %s", e)
            return False

    def get_relations_of(self, entity_id: str,
                          predicate: str = "") -> List[Dict[str, Any]]:
        try:
            q = "SELECT * FROM relations WHERE subject=? OR object=?"
            args: List[Any] = [entity_id, entity_id]
            if predicate:
                q += " AND predicate=?"
                args.append(predicate)
            with self._lock:
                cur = self._conn.execute(q, args)
                rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
            results = []
            for row in rows:
                d = dict(zip(cols, row))
                if isinstance(d.get("metadata"), str):
                    try:
                        d["metadata"] = json.loads(d["metadata"])
                    except json.JSONDecodeError:
                        d["metadata"] = {}
                results.append(d)
            return results
        except Exception:
            return []

    def get_all_entities(self, limit: int = 1000) -> List[Dict[str, Any]]:
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT id FROM entities ORDER BY updated_at DESC LIMIT ?",
                    (limit,))
                rows = cur.fetchall()
            return [e for (eid,) in rows if (e := self.get_entity(eid))]
        except Exception:
            return []

    def entity_count(self) -> int:
        try:
            with self._lock:
                return self._conn.execute(
                    "SELECT COUNT(*) FROM entities").fetchone()[0]
        except Exception:
            return 0

    def relation_count(self) -> int:
        try:
            with self._lock:
                return self._conn.execute(
                    "SELECT COUNT(*) FROM relations").fetchone()[0]
        except Exception:
            return 0

    def export_snapshot(self, path: str = "") -> str:
        path = path or self._json_path
        entities = self.get_all_entities()
        with self._lock:
            cur = self._conn.execute("SELECT * FROM relations")
            cols = [d[0] for d in cur.description]
            relations = [dict(zip(cols, r)) for r in cur.fetchall()]
        data = {
            "entities": {e.get("id", ""): e for e in entities},
            "relations": relations,
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        return path

    def import_snapshot(self, path: str = "") -> int:
        path = path or self._json_path
        if not os.path.exists(path):
            return 0
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        for eid, edata in data.get("entities", {}).items():
            self.add_entity(
                eid, edata.get("name", eid), edata.get("entity_type", ""),
                edata.get("attributes", {}), edata.get("confidence", 1.0),
                edata.get("source", "import"))
            count += 1
        for r in data.get("relations", []):
            self.add_relation(
                r["subject"], r["predicate"], r["object"],
                r.get("confidence", 1.0), r.get("source", "import"))
        return count

    def _after_write(self) -> None:
        self._change_count += 1
        if self._change_count % self._auto_snapshot_interval == 0:
            try:
                self.export_snapshot()
            except Exception as e:
                import logging
                logging.getLogger("tianshu.storage").warning("自动快照导出失败: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "entities": self.entity_count(), "relations": self.relation_count(),
            "db_path": self._db_path, "changes": self._change_count,
        }

    def close(self) -> None:
        if self._conn:
            self.export_snapshot()
            self._conn.close()
            self._conn = None

    def clear(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.execute("DELETE FROM relations")
                self._conn.execute("DELETE FROM entities")
                self._conn.commit()
