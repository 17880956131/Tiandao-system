from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
import numpy as np
import json
import time
import os
import sqlite3
import threading
from typing import Dict, Tuple, Optional, Any, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L1_0_definitions.constants.path_constants import resolve_rel
from common.L3_0_base import BaseModule


_logger = logging.getLogger(__name__)
class SnapshotTier(Enum):
    LIGHT = "light"
    STANDARD = "standard"
    FULL = "full"


class SnapDiffMode(Enum):
    FULL = "full"
    DELTA = "delta"
    SPARSE_DELTA = "sparse_delta"


@dataclass
class WeightSnapshot:
    snapshot_id: str
    tier: SnapshotTier = SnapshotTier.STANDARD
    timestamp: float = 0.0
    weights: Optional[Dict[str, np.ndarray]] = None
    weight_keys: List[str] = field(default_factory=list)
    weight_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    meta_params: Dict[str, Any] = field(default_factory=dict)
    parent_snapshot_id: Optional[str] = None
    diff_mode: SnapDiffMode = SnapDiffMode.FULL
    total_params: int = 0
    total_bytes: int = 0
    compression_ratio: float = 1.0
    label: str = ""
    arch_hash: str = ""
    arch_signature: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    covered_know_time_start: float = 0.0
    covered_know_time_end: float = 0.0
    covered_pub_time_start: float = 0.0
    covered_pub_time_end: float = 0.0
    alpha: 'Any' = None
    name: 'Any' = None
    score_after: 'Any' = None
    score_before: 'Any' = None
    tensor: 'Any' = None
    version: 'Any' = None

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()
        if self.created_at == 0.0:
            self.created_at = time.time()
        if self.weights and not self.weight_keys:
            self.weight_keys = list(self.weights.keys())
            self.weight_shapes = {
                k: v.shape for k, v in self.weights.items()
            }
            self.total_params = sum(v.size for v in self.weights.values())
            self.total_bytes = sum(v.nbytes for v in self.weights.values())

    def to_meta_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "tier": self.tier.value,
            "timestamp": self.timestamp,
            "weight_keys": self.weight_keys,
            "weight_shapes": {k: list(v) for k, v in self.weight_shapes.items()},
            "meta_params": self.meta_params,
            "parent_snapshot_id": self.parent_snapshot_id,
            "diff_mode": self.diff_mode.value,
            "total_params": self.total_params,
            "total_bytes": self.total_bytes,
            "compression_ratio": self.compression_ratio,
            "label": self.label,
            "arch_hash": self.arch_hash,
            "arch_signature": self.arch_signature,
            "created_at": self.created_at,
            "covered_know_time_start": self.covered_know_time_start,
            "covered_know_time_end": self.covered_know_time_end,
            "covered_pub_time_start": self.covered_pub_time_start,
            "covered_pub_time_end": self.covered_pub_time_end,
        }

    @classmethod
    def from_meta_dict(cls, data: Dict[str, Any], weights: Optional[Dict[str, np.ndarray]] = None) -> "WeightSnapshot":
        return cls(
            snapshot_id=data["snapshot_id"],
            tier=SnapshotTier(data["tier"]),
            timestamp=data["timestamp"],
            weights=weights,
            weight_keys=data.get("weight_keys", []),
            weight_shapes={k: tuple(v) for k, v in data.get("weight_shapes", {}).items()},
            meta_params=data.get("meta_params", {}),
            parent_snapshot_id=data.get("parent_snapshot_id"),
            diff_mode=SnapDiffMode(data.get("diff_mode", "full")),
            total_params=data.get("total_params", 0),
            total_bytes=data.get("total_bytes", 0),
            compression_ratio=data.get("compression_ratio", 1.0),
            label=data.get("label", ""),
            arch_hash=data.get("arch_hash", ""),
            arch_signature=data.get("arch_signature", {}),
            created_at=data.get("created_at", 0.0),
            covered_know_time_start=data.get("covered_know_time_start", 0.0),
            covered_know_time_end=data.get("covered_know_time_end", 0.0),
            covered_pub_time_start=data.get("covered_pub_time_start", 0.0),
            covered_pub_time_end=data.get("covered_pub_time_end", 0.0),
        )


class WeightSnapshotManager(BaseModule):
    """
    权重快照管理器

    分层存储策略：
    - LIGHT:  高频（每N步），仅存权重哈希+形状，用于快速回溯趋势
    - STANDARD: 中频（每~1000步或事件触发），存完整权重+差分压缩
    - FULL:   低频（每epoch或手动），完整权重+优化器状态+经验池

    核心功能：
    1. 时间戳索引的 SQLite 元数据库
    2. 差分压缩（只存与上一快照的 sparse delta）
    3. 线性插值：在无精确快照的时间点近似还原权重
    4. 自动清理：过期快照 + 仅保留代表性样本
    5. 兼容 SliceManager.set_weight_snapshot_callback 接口
    """

    def __init__(
        self,
        data_dir: str = None,
        retention_days: int = 90,
        max_full_snapshots: int = 20,
        max_standard_snapshots: int = 200,
        delta_threshold: float = 0.01,
        light_interval_steps: int = 10,
        standard_interval_steps: int = 1000,
        auto_cleanup: bool = True,
    ):
        super().__init__(name='WeightSnapshotManager')
        if data_dir is None:
            data_dir = resolve_rel("weight_snapshots")
        self.data_dir = data_dir
        self.retention_days = retention_days
        self.max_full_snapshots = max_full_snapshots
        self.max_standard_snapshots = max_standard_snapshots
        self.delta_threshold = delta_threshold
        self.light_interval_steps = light_interval_steps
        self.standard_interval_steps = standard_interval_steps
        self.auto_cleanup = auto_cleanup

        os.makedirs(data_dir, exist_ok=True)
        self._db_path = os.path.join(data_dir, "snapshot_index.db")
        self._lock = threading.RLock()
        self._step_counter = 0
        self._last_standard_snap_step = 0
        self._last_snapshot_id: Optional[str] = None
        self._init_db()

    def _init_db(self):
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    weight_keys TEXT DEFAULT '[]',
                    weight_shapes TEXT DEFAULT '{}',
                    meta_params TEXT DEFAULT '{}',
                    parent_snapshot_id TEXT,
                    diff_mode TEXT DEFAULT 'full',
                    total_params INTEGER DEFAULT 0,
                    total_bytes INTEGER DEFAULT 0,
                    compression_ratio REAL DEFAULT 1.0,
                    label TEXT DEFAULT '',
                    arch_hash TEXT DEFAULT '',
                    arch_signature TEXT DEFAULT '{}',
                    created_at REAL NOT NULL,
                    data_file TEXT DEFAULT '',
                    covered_know_time_start REAL DEFAULT 0,
                    covered_know_time_end REAL DEFAULT 0,
                    covered_pub_time_start REAL DEFAULT 0,
                    covered_pub_time_end REAL DEFAULT 0
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_snap_timestamp ON snapshots(timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_snap_tier ON snapshots(tier)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_snap_parent ON snapshots(parent_snapshot_id)"
            )
            conn.commit()
            conn.close()

    def _data_file_path(self, snapshot_id: str) -> str:
        return os.path.join(self.data_dir, f"{snapshot_id}.npz")

    def take_snapshot(
        self,
        weights: Dict[str, np.ndarray],
        meta_params: Optional[Dict[str, Any]] = None,
        tier: SnapshotTier = SnapshotTier.STANDARD,
        label: str = "",
        reason: str = "auto",
    ) -> str:
        with self._lock:
            snapshot_id = f"wsnap_{int(time.time() * 1000)}_{reason[:12]}"
            meta_params = meta_params or {}

            parent_id = None
            diff_mode = SnapDiffMode.FULL
            weights_to_store = {}
            compression_ratio = 1.0

            if tier != SnapshotTier.LIGHT:
                if self._last_snapshot_id is not None:
                    prev_path = self._data_file_path(self._last_snapshot_id)
                    if os.path.exists(prev_path):
                        try:
                            prev_data = np.load(prev_path, allow_pickle=False)
                            prev_weights = {k: prev_data[f"w_{k}"] for k in prev_data.files
                                            if k.startswith("w_")}
                            if prev_weights:
                                delta, is_sparse = self._compute_weight_delta(
                                    weights, prev_weights
                                )
                                parent_id = self._last_snapshot_id
                                if is_sparse:
                                    diff_mode = SnapDiffMode.SPARSE_DELTA
                                    weights_to_store = self._encode_sparse_delta(delta, weights, prev_weights)
                                else:
                                    diff_mode = SnapDiffMode.DELTA
                                    weights_to_store = {f"d_{k}": v for k, v in delta.items()}
                                total_orig = sum(v.nbytes for v in weights.values())
                                total_delta = sum(v.nbytes for v in weights_to_store.values())
                                compression_ratio = total_delta / max(total_orig, 1)
                            else:
                                weights_to_store = {f"w_{k}": v for k, v in weights.items()}
                        except Exception:
                            weights_to_store = {f"w_{k}": v for k, v in weights.items()}
                    else:
                        weights_to_store = {f"w_{k}": v for k, v in weights.items()}
                else:
                    weights_to_store = {f"w_{k}": v for k, v in weights.items()}
            else:
                for k, v in weights.items():
                    weights_to_store[f"h_{k}"] = np.array(
                        [hash(v.tobytes()) & 0x7FFFFFFF, v.shape[0] if v.ndim > 0 else 1],
                        dtype=np.int64,
                    )

            snap = WeightSnapshot(
                snapshot_id=snapshot_id,
                tier=tier,
                timestamp=time.time(),
                weights=weights if tier != SnapshotTier.LIGHT else None,
                weight_keys=list(weights.keys()),
                weight_shapes={k: v.shape for k, v in weights.items()},
                meta_params=meta_params,
                parent_snapshot_id=parent_id,
                diff_mode=diff_mode,
                total_params=sum(v.size for v in weights.values()),
                total_bytes=sum(v.nbytes for v in weights.values()),
                compression_ratio=compression_ratio,
                label=label,
                arch_hash=self.compute_arch_hash(weights),
                arch_signature=self.compute_arch_signature(weights),
            )

            if weights_to_store:
                np.savez_compressed(
                    self._data_file_path(snapshot_id),
                    **weights_to_store,
                )

            row = snap.to_meta_dict()
            row["weight_keys"] = json.dumps(row["weight_keys"])
            row["weight_shapes"] = json.dumps({k: list(v) for k, v in snap.weight_shapes.items()})
            row["meta_params"] = json.dumps(row["meta_params"], ensure_ascii=False)
            row["arch_signature"] = json.dumps(row["arch_signature"], ensure_ascii=False)
            row["data_file"] = self._data_file_path(snapshot_id) if weights_to_store else ""

            conn = sqlite3.connect(self._db_path)
            cols = ", ".join(row.keys())
            placeholders = ", ".join(["?"] * len(row))
            conn.execute(
                f"INSERT OR REPLACE INTO snapshots ({cols}) VALUES ({placeholders})",
                list(row.values()),
            )
            conn.commit()
            conn.close()

            self._last_snapshot_id = snapshot_id
            self._last_standard_snap_step = self._step_counter

            if self.auto_cleanup and tier in (SnapshotTier.STANDARD, SnapshotTier.FULL):
                self._maybe_cleanup()

            return snapshot_id

    def _compute_weight_delta(
        self,
        current: Dict[str, np.ndarray],
        previous: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], bool]:
        delta = {}
        total_abs_diff = 0.0
        total_abs_val = 0.0
        key_count = 0

        for k in current:
            if k not in previous:
                delta[k] = current[k].copy()
                continue
            cur = current[k]
            prev = previous[k]
            if cur.shape != prev.shape:
                delta[k] = cur.copy()
                continue
            d = cur.astype(np.float32) - prev.astype(np.float32)
            delta[k] = d
            total_abs_diff += float(np.sum(np.abs(d)))
            total_abs_val += float(np.sum(np.abs(cur)))
            key_count += 1

        is_sparse = False
        if key_count > 0 and total_abs_val > 1e-8:
            change_ratio = total_abs_diff / total_abs_val
            is_sparse = change_ratio < self.delta_threshold

        return delta, is_sparse

    def _encode_sparse_delta(
        self,
        delta: Dict[str, np.ndarray],
        current: Dict[str, np.ndarray],
        previous: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        encoded = {}
        for k in delta:
            d = delta[k]
            if d.size == 0:
                encoded[f"z_{k}"] = np.array([0], dtype=np.int32)
                continue
            mask = np.abs(d) > np.mean(np.abs(current.get(k, d))) * self.delta_threshold * 10
            if not np.any(mask):
                encoded[f"z_{k}"] = np.array([0], dtype=np.int32)
                continue
            indices = np.where(mask)
            values = d[mask]
            encoded[f"i_{k}"] = np.array(indices, dtype=np.int32)
            encoded[f"v_{k}"] = values.astype(np.float32)
            encoded[f"s_{k}"] = np.array(d.shape, dtype=np.int32)
        return encoded

    def load_snapshot(self, snapshot_id: str) -> Optional[WeightSnapshot]:
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)
            )
            row = cursor.fetchone()
            conn.close()
            if row is None:
                return None

            data = dict(row)
            data["weight_keys"] = json.loads(data.get("weight_keys", "[]"))
            data["weight_shapes"] = json.loads(data.get("weight_shapes", "{}"))
            data["meta_params"] = json.loads(data.get("meta_params", "{}"))

            data_file = data.pop("data_file", "")
            weights = None
            if data_file and os.path.exists(data_file):
                loaded = np.load(data_file, allow_pickle=False)
                diff_mode = SnapDiffMode(data.get("diff_mode", "full"))

                if diff_mode == SnapDiffMode.FULL:
                    weights = {
                        k.replace("w_", "", 1): loaded[k]
                        for k in loaded.files if k.startswith("w_")
                    }

                elif diff_mode in (SnapDiffMode.DELTA, SnapDiffMode.SPARSE_DELTA):
                    parent_id = data.get("parent_snapshot_id")
                    if parent_id:
                        parent_snap = self.load_snapshot(parent_id)
                        if parent_snap and parent_snap.weights:
                            base = parent_snap.weights
                            if diff_mode == SnapDiffMode.SPARSE_DELTA:
                                weights = self._decode_sparse_delta(loaded, base)
                            else:
                                weights = {
                                    k.replace("d_", "", 1): base.get(k.replace("d_", "", 1), np.zeros(1)).astype(np.float32) + loaded[k].astype(np.float32)
                                    for k in loaded.files if k.startswith("d_")
                                }
                            for k in data["weight_keys"]:
                                if k not in weights:
                                    weights[k] = loaded.get(f"d_{k}", loaded.get(f"w_{k}"))
                    if weights is None:
                        weights = {
                            k.replace("w_", "", 1): loaded[k]
                            for k in loaded.files if k.startswith("w_")
                        }

                elif diff_mode == SnapDiffMode.DELTA and weights is None:
                    weights = {
                        k.replace("d_", "", 1): loaded[k]
                        for k in loaded.files if k.startswith("d_")
                    }

                if weights:
                    for k in list(weights.keys()):
                        weights[k] = weights[k]

            return WeightSnapshot.from_meta_dict(data, weights=weights if weights else None)

    def load_snapshot_mmap(self, snapshot_id: str) -> Optional[WeightSnapshot]:
        """使用内存映射加载大切片，避免全部读入内存"""
        with self._lock:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)
            )
            row = cursor.fetchone()
            conn.close()
            if row is None:
                return None

            data = dict(row)
            data["weight_keys"] = json.loads(data.get("weight_keys", "[]"))
            data["weight_shapes"] = json.loads(data.get("weight_shapes", "{}"))
            data["meta_params"] = json.loads(data.get("meta_params", "{}"))
            data_file = data.pop("data_file", "")

            weights = None
            if data_file and os.path.exists(data_file):
                diff_mode = SnapDiffMode(data.get("diff_mode", "full"))
                if diff_mode == SnapDiffMode.FULL:
                    weights = {}
                    with np.load(data_file, allow_pickle=False, mmap_mode='r') as loaded:
                        for k in loaded.files:
                            if k.startswith("w_"):
                                key = k.replace("w_", "", 1)
                                weights[key] = np.array(loaded[k])
                else:
                    return self.load_snapshot(snapshot_id)

            return WeightSnapshot.from_meta_dict(data, weights=weights)

    def compute_arch_hash(self, weights: Dict[str, np.ndarray]) -> str:
        """计算架构签名哈希。对形状和键名排序后取SHA256，确保同构切片可互验"""
        sig = sorted(
            f"{k}:{list(v.shape)}" for k, v in weights.items()
        )
        return hashlib.sha256("|".join(sig).encode()).hexdigest()[:16]

    def compute_arch_signature(self, weights: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """计算完整架构签名：层数、维度、注意力头数、FFN维度、词表大小"""
        sig = {}
        for k, v in weights.items():
            shape = list(v.shape)
            if "embedding" in k and "weight" in k and len(shape) >= 2:
                sig["vocab_size"] = shape[0]
                sig["d_model"] = shape[1]
            if "output" in k and "weight" in k and len(shape) >= 2:
                sig["vocab_size"] = sig.get("vocab_size", shape[0])
                sig["d_model"] = shape[1]

        block_indices = set()
        for k in weights:
            if "blocks." in k or "layer." in k:
                try:
                    parts = k.replace("blocks.", " ").replace("layer.", " ").split(".")
                    idx = int(parts[1]) if len(parts) > 1 else None
                    if idx is not None:
                        block_indices.add(idx)
                except (ValueError, IndexError) as e:
                    _logger.warning("compute_arch_signature 操作失败: %s", e)
        sig["n_layers"] = max(block_indices, default=0)

        sig.setdefault("d_model", 512)
        sig.setdefault("vocab_size", 32000)
        sig["n_heads"] = sig.get("n_heads", 8)
        sig["ff_dim"] = sig.get("ff_dim", sig["d_model"] * 4)
        return sig

    def verify_arch_compat(self, snapshot_id: str, weights: Optional[Dict[str, np.ndarray]] = None) -> Tuple[bool, str]:
        """验证快照的架构哈希是否与当前权重匹配"""
        snap = self.load_snapshot(snapshot_id)
        if snap is None:
            return False, f"快照 {snapshot_id} 不存在"

        if not snap.arch_hash:
            return True, "快照无架构哈希记录（旧格式兼容）"

        if weights is None:
            return True, "无当前权重可对比"

        current_hash = self.compute_arch_hash(weights)
        if current_hash == snap.arch_hash:
            return True, f"架构一致 ({current_hash})"

        return False, (
            f"架构不匹配: 快照={snap.arch_hash[:8]} 当前={current_hash[:8]}。"
            f"快照签名={snap.arch_signature.get('d_model','?')}d,"
            f"当前签名={self.compute_arch_signature(weights).get('d_model','?')}d"
        )

    def _decode_sparse_delta(
        self, loaded: Dict[str, np.ndarray], base_weights: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        weights = {}
        for k, v in base_weights.items():
            w = v.astype(np.float32).copy()
            i_key = f"i_{k}"
            v_key = f"v_{k}"
            if i_key in loaded and v_key in loaded:
                indices = loaded[i_key]
                values = loaded[v_key]
                if indices.size > 0 and values.size > 0:
                    flat_idx = np.ravel_multi_index(
                        (indices[0], indices[1]) if indices.ndim > 1 else (indices, np.zeros_like(indices)),
                        w.shape,
                        mode='clip',
                    ) if indices.ndim > 1 else indices
                    w_flat = w.ravel()
                    for idx, val in zip(flat_idx, values):
                        if idx < len(w_flat):
                            w_flat[idx] += val
                    w = w_flat.reshape(w.shape)
            weights[k] = w
        return weights

    def take_tick_snapshot(
        self,
        weights: Dict[str, np.ndarray],
        meta_params: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Optional[str]:
        self._step_counter += 1
        if force:
            return self.take_snapshot(weights, meta_params, tier=SnapshotTier.STANDARD, reason="force")

        steps_since = self._step_counter - self._last_standard_snap_step
        if steps_since >= self.standard_interval_steps:
            return self.take_snapshot(weights, meta_params, tier=SnapshotTier.STANDARD, reason="periodic")

        if self._step_counter % self.light_interval_steps == 0:
            return self.take_snapshot(weights, meta_params, tier=SnapshotTier.LIGHT, reason="light")

        return None

    def get_snapshot_callback(self) -> Callable[[], Optional[str]]:
        _weights_ref = [None]

        def set_weights(w):
            _weights_ref[0] = w

        def callback() -> Optional[str]:
            w = _weights_ref[0]
            if w is None:
                return self._last_snapshot_id
            sid = self.take_tick_snapshot(w)
            return sid if sid else self._last_snapshot_id

        callback.set_weights = set_weights
        return callback

    def find_snapshots_at_time(
        self, target_time: float, before: bool = True, after: bool = True
    ) -> Dict[str, Optional[str]]:
        with self._lock:
            result = {"before": None, "after": None, "closest": None}
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row

            if before:
                cursor = conn.execute(
                    "SELECT snapshot_id FROM snapshots WHERE tier != 'light' AND timestamp <= ? ORDER BY timestamp DESC LIMIT 1",
                    (target_time,),
                )
                row = cursor.fetchone()
                if row:
                    result["before"] = row["snapshot_id"]

            if after:
                cursor = conn.execute(
                    "SELECT snapshot_id FROM snapshots WHERE tier != 'light' AND timestamp >= ? ORDER BY timestamp ASC LIMIT 1",
                    (target_time,),
                )
                row = cursor.fetchone()
                if row:
                    result["after"] = row["snapshot_id"]

            cursor = conn.execute(
                "SELECT snapshot_id FROM snapshots WHERE tier != 'light' ORDER BY ABS(timestamp - ?) LIMIT 1",
                (target_time,),
            )
            row = cursor.fetchone()
            if row:
                result["closest"] = row["snapshot_id"]

            conn.close()
            return result

    def interpolate_weights(
        self,
        target_time: float,
    ) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
        nearby = self.find_snapshots_at_time(target_time)

        info = {
            "target_time": target_time,
            "before_id": nearby["before"],
            "after_id": nearby["after"],
            "closest_id": nearby["closest"],
            "method": "none",
        }

        snap_before = self.load_snapshot(nearby["before"]) if nearby["before"] else None
        snap_after = self.load_snapshot(nearby["after"]) if nearby["after"] else None

        if snap_before is None and snap_after is None:
            return None, info

        if snap_before is None:
            info["method"] = "nearest_after"
            return snap_after.weights, info

        if snap_after is None:
            info["method"] = "nearest_before"
            return snap_before.weights, info

        if nearby["before"] == nearby["after"]:
            info["method"] = "exact"
            return snap_before.weights, info

        if snap_before.weights is None or snap_after.weights is None:
            info["method"] = "nearest"
            snap = snap_before if snap_before.weights else snap_after
            return snap.weights, info

        t1 = snap_before.timestamp
        t2 = snap_after.timestamp
        if abs(t2 - t1) < 1e-6:
            info["method"] = "exact"
            return snap_before.weights, info

        alpha = max(0.0, min(1.0, (target_time - t1) / (t2 - t1)))
        info["method"] = "linear_interpolation"
        info["alpha"] = alpha

        w_before = snap_before.weights
        w_after = snap_after.weights
        interpolated = {}

        all_keys = set(w_before.keys()) | set(w_after.keys())
        for k in all_keys:
            if k not in w_before:
                interpolated[k] = w_after[k].copy()
            elif k not in w_after:
                interpolated[k] = w_before[k].copy()
            else:
                vb = w_before[k]
                va = w_after[k]
                if vb.shape == va.shape:
                    interpolated[k] = ((1.0 - alpha) * vb.astype(np.float32) + alpha * va.astype(np.float32))
                else:
                    interpolated[k] = vb.copy()

        return interpolated, info

    def load_weights_for_slice(self, feature_slice: Any) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
        wid = getattr(feature_slice, "weight_snapshot_id", None)
        info = {"method": "direct", "snapshot_id": wid}

        if wid:
            snap = self.load_snapshot(wid)
            if snap and snap.weights:
                return snap.weights, info

        target_time = getattr(feature_slice, "start_time", getattr(feature_slice, "end_time", time.time()))
        info["method"] = "interpolated"
        return self.interpolate_weights(target_time)

    def delete_snapshot(self, snapshot_id: str) -> bool:
        with self._lock:
            try:
                data_file = self._data_file_path(snapshot_id)
                if os.path.exists(data_file):
                    os.remove(data_file)
                conn = sqlite3.connect(self._db_path)
                conn.execute(
                    "UPDATE snapshots SET parent_snapshot_id = NULL WHERE parent_snapshot_id = ?",
                    (snapshot_id,),
                )
                conn.execute("DELETE FROM snapshots WHERE snapshot_id = ?", (snapshot_id,))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                self.logger.error("删除快照失败: %s", e)
                return False

    def _maybe_cleanup(self):
        if not self.auto_cleanup:
            return

        cutoff = time.time() - self.retention_days * 86400
        try:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row

            cursor = conn.execute(
                "SELECT snapshot_id FROM snapshots WHERE tier = 'light' AND created_at < ?",
                (cutoff,),
            )
            for row in cursor.fetchall():
                self.delete_snapshot(row["snapshot_id"])

            cursor = conn.execute(
                "SELECT snapshot_id FROM snapshots WHERE tier = 'full' ORDER BY created_at DESC"
            )
            full_ids = [row["snapshot_id"] for row in cursor.fetchall()]
            if len(full_ids) > self.max_full_snapshots:
                for sid in full_ids[self.max_full_snapshots:]:
                    self.delete_snapshot(sid)

            cursor = conn.execute(
                "SELECT snapshot_id FROM snapshots WHERE tier = 'standard' ORDER BY created_at DESC"
            )
            std_ids = [row["snapshot_id"] for row in cursor.fetchall()]
            if len(std_ids) > self.max_standard_snapshots:
                set(std_ids[:self.max_standard_snapshots])
                keep_every_n = max(1, len(std_ids) // self.max_standard_snapshots)
                for i, sid in enumerate(std_ids[self.max_standard_snapshots:]):
                    if (i + self.max_standard_snapshots) % keep_every_n != 0:
                        self.delete_snapshot(sid)

            conn.close()
        except Exception as e:
            self.logger.warning("清理快照失败: %s", e)

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row

                cursor = conn.execute(
                    "SELECT COUNT(*) as cnt, tier FROM snapshots GROUP BY tier"
                )
                by_tier = {row["tier"]: row["cnt"] for row in cursor.fetchall()}

                cursor = conn.execute(
                    "SELECT MIN(timestamp) as t0, MAX(timestamp) as t1, COUNT(*) as total, SUM(total_bytes) as total_bytes FROM snapshots"
                )
                row = cursor.fetchone()
                conn.close()

                return {
                    "total_snapshots": row["total"] or 0,
                    "by_tier": by_tier,
                    "time_span_start": row["t0"],
                    "time_span_end": row["t1"],
                    "total_storage_bytes": row["total_bytes"] or 0,
                    "last_snapshot_id": self._last_snapshot_id,
                }
            except Exception as e:
                self.logger.error("统计失败: %s", e)
                return {"error": str(e)}

    def get_snapshots_in_range(
        self, t_start: float, t_end: float, tier: Optional[SnapshotTier] = None
    ) -> List[str]:
        with self._lock:
            try:
                if tier:
                    query = "SELECT snapshot_id FROM snapshots WHERE timestamp >= ? AND timestamp <= ? AND tier = ? ORDER BY timestamp"
                    params = [t_start, t_end, tier.value]
                else:
                    query = "SELECT snapshot_id FROM snapshots WHERE timestamp >= ? AND timestamp <= ? ORDER BY timestamp"
                    params = [t_start, t_end]

                conn = sqlite3.connect(self._db_path)
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(query, params)
                ids = [row["snapshot_id"] for row in cursor.fetchall()]
                conn.close()
                return ids
            except Exception as e:
                self.logger.error("查询时间范围失败: %s", e)
                return []


__all__ = [
    "SnapshotTier",
    "SnapDiffMode",
    "WeightSnapshot",
    "WeightSnapshotManager",
]
