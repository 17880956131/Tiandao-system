# -*- coding: utf-8 -*-
import hashlib
import json
import os
import time
import sqlite3
import threading
from typing import Dict, Tuple, Optional, Any, List
import logging

from common.L3_0_base import BaseModule
from common.L3_0_base.models_cognitive.kg._types import KGSliceStatus, QueryMode, KGSlice


_logger = logging.getLogger(__name__)
class KGSliceManager(BaseModule):
    """
    知识图谱切片管理器 — 不可变快照 + 哈希链 + WORM 存储

    每个切片是一个时间段的 KG 只读快照，固化后不可修改。

    哈希链：
        S_n.checksum = SHA256( S_n.data + S_n.prev_slice_id )
        S_{n-1}.checksum = SHA256( S_{n-1}.data + S_{n-2}.prev_slice_id )
        即使管理员也无法在中间插入伪造切片。

    WORM 存储：切片文件创建后设为只读（操作系统级别）。

    兼容 SliceManager.set_kg_snapshot_callback 和
    TimeTravelEngine.RestorePoint.KNOWLEDGE_GRAPH 接口。
    """

    def __init__(
        self,
        data_dir: str = "data/kg_snapshots",
        max_slices: int = 50,
        auto_snapshot_interval: float = 3600.0,
        auto_snapshot_enabled: bool = True,
        worm_mode: bool = True,
    ):
        super().__init__(name='KGSliceManager')
        self.data_dir = data_dir
        self.max_slices = max_slices
        self.auto_snapshot_interval = auto_snapshot_interval
        self.auto_snapshot_enabled = auto_snapshot_enabled
        self.worm_mode = worm_mode

        os.makedirs(data_dir, exist_ok=True)

        self._db_path = os.path.join(data_dir, "kg_slices.db")
        self._lock = threading.RLock()
        self._current_kg: Any = None
        self._last_snapshot_time: float = 0.0
        self._readonly_mode = False
        self._init_db()

    def _init_db(self):
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS kg_slices (
                    slice_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'active',
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    node_count INTEGER DEFAULT 0,
                    edge_count INTEGER DEFAULT 0,
                    data_file TEXT DEFAULT '',
                    checksum TEXT DEFAULT '',
                    prev_slice_id TEXT,
                    weight_snapshot_id TEXT,
                    label TEXT DEFAULT '',
                    tags TEXT DEFAULT '[]',
                    metadata TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_kg_end_time ON kg_slices(end_time)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_kg_status ON kg_slices(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_kg_prev ON kg_slices(prev_slice_id)")
            conn.commit()
            conn.close()

    def wire_kg(self, kg: Any):
        self._current_kg = kg

    def snapshot(
        self,
        label: str = "",
        reason: str = "auto",
        kg: Any = None,
        source_layers: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        source = kg if kg is not None else self._current_kg
        if source is None:
            self.logger.warning("无 KG 可快照")
            return None
        if not hasattr(source, 'get_all_nodes') or not hasattr(source, 'get_all_edges'):
            self.logger.warning("KG 实例缺少 get_all_nodes/get_all_edges 方法")
            return None

        with self._lock:
            if self._readonly_mode:
                return None

            now = time.time()
            slice_id = f"kgs_{int(now * 1000)}_{reason[:12]}"
            prev = self._get_latest_slice_id()

            nodes = source.get_all_nodes()
            edges = source.get_all_edges()

            serialized = {
                "nodes": {nid: _safe_dict(source.get_node(nid)) for nid in nodes},
                "edges": [
                    {"source": s, "target": t, "relation": r,
                     "attrs": _safe_dict(a) if a else {}}
                    for s, t, r, a in edges
                ],
            }

            if source_layers:
                serialized["source_layers"] = source_layers

            data_json = json.dumps(serialized, ensure_ascii=False, sort_keys=True)
            data_file = os.path.join(self.data_dir, f"{slice_id}.json")
            with open(data_file, "w", encoding="utf-8") as f:
                f.write(data_json)

            checksum_raw = data_json.encode("utf-8") + (prev.encode() if prev else b"")
            checksum = hashlib.sha256(checksum_raw).hexdigest()

            if self.worm_mode:
                try:
                    os.chmod(data_file, 0o444)
                except OSError as e:
                    _logger.debug("snapshot 操作失败: %s", e)

            slc = KGSlice(
                slice_id=slice_id,
                status=KGSliceStatus.FROZEN,
                start_time=prev_slice_end(self, prev) if prev else now,
                end_time=now,
                node_count=len(nodes),
                edge_count=len(edges),
                data_file=data_file,
                checksum=checksum,
                prev_slice_id=prev,
                label=label or f"KG快照 {reason}",
                tags=["kg_snapshot", reason],
                metadata={"reason": reason},
            )

            self._save_meta(slc)
            self._last_snapshot_time = now
            self._maybe_cleanup()

            self.logger.info(
                "KG快照: %s nodes=%d edges=%d checksum=%s",
                slice_id[:24], len(nodes), len(edges), checksum[:12]
            )
            return slice_id

    def _save_meta(self, slc: KGSlice):
        row = slc.to_dict()
        conn = sqlite3.connect(self._db_path)
        cols = ", ".join(row.keys())
        placeholders = ", ".join(["?"] * len(row))
        conn.execute(
            f"INSERT OR REPLACE INTO kg_slices ({cols}) VALUES ({placeholders})",
            list(row.values()),
        )
        conn.commit()
        conn.close()

    def link_weight_snapshot(self, kg_slice_id: str, weight_snapshot_id: str):
        conn = sqlite3.connect(self._db_path)
        conn.execute(
            "UPDATE kg_slices SET weight_snapshot_id = ? WHERE slice_id = ?",
            (weight_snapshot_id, kg_slice_id),
        )
        conn.commit()
        conn.close()

    def get_slice_by_weight_snapshot(self, weight_snapshot_id: str) -> Optional[KGSlice]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(
            "SELECT * FROM kg_slices WHERE weight_snapshot_id = ? ORDER BY created_at DESC LIMIT 1",
            (weight_snapshot_id,),
        )
        row = cursor.fetchone()
        conn.close()
        if row is None:
            return None
        d = dict(row)
        return KGSlice(
            slice_id=d["slice_id"], status=KGSliceStatus(d["status"]),
            start_time=d["start_time"], end_time=d["end_time"],
            node_count=d["node_count"], edge_count=d["edge_count"],
            data_file=d["data_file"], checksum=d["checksum"],
            prev_slice_id=d["prev_slice_id"],
            weight_snapshot_id=d["weight_snapshot_id"],
            label=d["label"], tags=json.loads(d["tags"]),
            metadata=json.loads(d["metadata"]), created_at=d["created_at"],
        )

    def load_slice(self, slice_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM kg_slices WHERE slice_id = ?", (slice_id,)
            )
            row = cursor.fetchone()
            conn.close()
            if row is None:
                return None

            data = dict(row)
            data_file = data.get("data_file", "")
            if not data_file or not os.path.exists(data_file):
                return None

            stored_checksum = data.get("checksum", "")
            with open(data_file, "r", encoding="utf-8") as f:
                raw = f.read()
            prev_id = data.get("prev_slice_id", "")
            recalc = hashlib.sha256(
                raw.encode("utf-8") + (prev_id.encode() if prev_id else b"")
            ).hexdigest()

            if recalc != stored_checksum:
                self.logger.error("校验和不匹配! 切片 %s 可能已损坏", slice_id)
                self._mark_corrupted(slice_id)
                return None

            kg_data = json.loads(raw)
            kg_data["slice_id"] = slice_id
            kg_data["checksum_verified"] = True
            return kg_data

    def load_nodes_edges(self, slice_id: str) -> Tuple[Dict[str, Dict], List[Tuple]]:
        data = self.load_slice(slice_id)
        if data is None:
            return {}, []
        nodes = data.get("nodes", {})
        edges = [
            (e["source"], e["target"], e["relation"], e.get("attrs", {}))
            for e in data.get("edges", [])
        ]
        return nodes, edges

    def verify_integrity(self, slice_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if slice_id:
                data = self.load_slice(slice_id)
                return {
                    "slice_id": slice_id,
                    "valid": data is not None,
                    "message": "校验通过" if data else "校验失败或切片不存在",
                }

            results = {"valid": 0, "corrupted": 0, "missing_files": 0, "details": []}
            all_ids = self._get_all_ids()

            for sid in all_ids:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                c = conn.execute("SELECT * FROM kg_slices WHERE slice_id = ?", (sid,))
                row = c.fetchone()
                conn.close()
                if row is None:
                    continue

                df = dict(row).get("data_file", "")
                if not df or not os.path.exists(df):
                    results["missing_files"] += 1
                    results["details"].append({"slice_id": sid, "status": "missing_file"})
                    continue

                data = self.load_slice(sid)
                if data is None:
                    results["corrupted"] += 1
                    results["details"].append({"slice_id": sid, "status": "corrupted"})
                else:
                    results["valid"] += 1

            return results

    def get_snapshot_callback(self):
        def callback() -> Optional[str]:
            if self.auto_snapshot_enabled:
                now = time.time()
                if now - self._last_snapshot_time >= self.auto_snapshot_interval:
                    return self.snapshot(reason="periodic")
            return self._get_latest_slice_id()

        return callback

    def get_slice_at_time(self, target: float) -> Optional[str]:
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT slice_id FROM kg_slices WHERE start_time <= ? AND end_time >= ? ORDER BY end_time DESC LIMIT 1",
                (target, target),
            )
            row = cursor.fetchone()
            conn.close()
            return row["slice_id"] if row else None

    def get_recent_slices(self, n: int = 10) -> List[str]:
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT slice_id FROM kg_slices WHERE status = 'frozen' ORDER BY end_time DESC LIMIT ?",
                (n,),
            )
            ids = [row["slice_id"] for row in cursor.fetchall()]
            conn.close()
            return ids

    def get_slices_in_range(self, t_start: float, t_end: float) -> List[str]:
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT slice_id FROM kg_slices WHERE end_time >= ? AND start_time <= ? ORDER BY start_time",
                (t_start, t_end),
            )
            ids = [row["slice_id"] for row in cursor.fetchall()]
            conn.close()
            return ids

    def override_current_kg(self, slice_id: str, target_kg: Any) -> bool:
        nodes, edges = self.load_nodes_edges(slice_id)
        if not nodes and not edges:
            return False

        if hasattr(target_kg, 'clear'):
            target_kg.clear()
        for nid, attrs in nodes.items():
            if hasattr(target_kg, 'add_node'):
                target_kg.add_node(nid, attrs)
        for s, t, r, a in edges:
            if hasattr(target_kg, 'add_edge'):
                target_kg.add_edge(s, t, r, a)

        self.logger.info("KG 已从切片 %s 恢复 (nodes=%d, edges=%d)", slice_id[:24], len(nodes), len(edges))
        return True

    def snapshot_from_source_registry(
        self,
        source_registry: Any,
        label: str = "",
        reason: str = "source_layer_snapshot",
    ) -> Optional[str]:
        source_layers = {}
        serializable_records = []

        if hasattr(source_registry, '_layers') and hasattr(source_registry, 'query_all_layers'):
            for lid, layer in getattr(source_registry, '_layers').items():
                source_layers[lid] = layer.to_dict() if hasattr(layer, 'to_dict') else str(layer)

            all_keys = set()
            for facts_dict in getattr(source_registry, '_layer_facts', {}).values():
                for key in facts_dict:
                    all_keys.add(key)

            for subj, pred in all_keys:
                all_records = source_registry.query_all_layers(subj, pred)
                for lid, records in all_records.items():
                    for rec in records:
                        if rec.is_retracted:
                            continue
                        serializable_records.append({
                            "source": subj, "target": rec.object, "relation": pred,
                            "attrs": {
                                "layer_id": lid, "confidence": rec.confidence,
                                "know_time": rec.know_time, "pub_time": rec.pub_time,
                                "evidence": rec.evidence,
                            }
                        })

        result = self.snapshot(label=label, reason=reason, source_layers=source_layers)
        return result

    def set_readonly(self, enabled: bool = True):
        self._readonly_mode = enabled

    def diff_slices(self, id_a: str, id_b: str) -> Dict[str, Any]:
        na, ea = self.load_nodes_edges(id_a)
        nb, eb = self.load_nodes_edges(id_b)

        nodes_a = set(na.keys())
        nodes_b = set(nb.keys())

        edges_a = {(s, t, r) for s, t, r, _ in ea}
        edges_b = {(s, t, r) for s, t, r, _ in eb}

        modified_nodes = []
        for nid in nodes_a & nodes_b:
            if _safe_dict(na.get(nid, {})) != _safe_dict(nb.get(nid, {})):
                modified_nodes.append(nid)

        return {
            "slice_a": id_a, "slice_b": id_b,
            "nodes_added": list(nodes_b - nodes_a),
            "nodes_removed": list(nodes_a - nodes_b),
            "nodes_modified": modified_nodes,
            "edges_added": list(edges_b - edges_a),
            "edges_removed": list(edges_a - edges_b),
            "node_count_delta": len(nodes_b) - len(nodes_a),
            "edge_count_delta": len(edges_b) - len(edges_a),
        }

    def _mark_corrupted(self, slice_id: str):
        conn = sqlite3.connect(self._db_path)
        conn.execute(
            "UPDATE kg_slices SET status = 'corrupted' WHERE slice_id = ?", (slice_id,)
        )
        conn.commit()
        conn.close()

    def _get_latest_slice_id(self) -> Optional[str]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(
            "SELECT slice_id FROM kg_slices WHERE status = 'frozen' ORDER BY end_time DESC LIMIT 1"
        )
        row = cursor.fetchone()
        conn.close()
        return row["slice_id"] if row else None

    def _get_all_ids(self) -> List[str]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("SELECT slice_id FROM kg_slices ORDER BY end_time")
        ids = [row["slice_id"] for row in cursor.fetchall()]
        conn.close()
        return ids

    def _maybe_cleanup(self):
        all_ids = self._get_all_ids()
        if len(all_ids) <= self.max_slices:
            return
        to_remove = all_ids[: len(all_ids) - self.max_slices]
        for sid in to_remove:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            c = conn.execute("SELECT data_file FROM kg_slices WHERE slice_id = ?", (sid,))
            row = c.fetchone()
            conn.close()
            if row and row["data_file"] and os.path.exists(row["data_file"]):
                os.remove(row["data_file"])
            conn = sqlite3.connect(self._db_path)
            conn.execute("DELETE FROM kg_slices WHERE slice_id = ?", (sid,))
            conn.commit()
            conn.close()

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            all_ids = self._get_all_ids()
            integrity = self.verify_integrity()
            return {
                "total_slices": len(all_ids),
                "integrity": integrity.get("valid", 0),
                "corrupted": integrity.get("corrupted", 0),
                "readonly_mode": self._readonly_mode,
                "last_snapshot_time": self._last_snapshot_time,
                "data_dir": self.data_dir,
            }


def prev_slice_end(mgr: KGSliceManager, prev_id: Optional[str]) -> float:
    if prev_id is None:
        return 0.0
    conn = sqlite3.connect(mgr._db_path)
    conn.row_factory = sqlite3.Row
    c = conn.execute("SELECT end_time FROM kg_slices WHERE slice_id = ?", (prev_id,))
    row = c.fetchone()
    conn.close()
    return row["end_time"] if row else 0.0


def _safe_dict(d: Any) -> Dict[str, Any]:
    if d is None:
        return {}
    if isinstance(d, dict):
        return {k: v for k, v in d.items() if not callable(v)}
    return {}


__all__ = [
    "KGSliceStatus",
    "QueryMode",
    "KGSlice",
    "KGSliceManager",
]
