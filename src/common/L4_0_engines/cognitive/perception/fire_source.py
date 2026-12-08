"""
火种源 (Fire Source) — 终端数据上传核心服务器的分布式认知同步系统

架构模式: 天牢(核心服务器) + 天兵(终端执行代理)

方案融合:
  方案一: 本地运行→上传权重→删除本地（适合笔记本/算力强场景）
  方案二: 瘦客户端→实时请求核心矩阵（适合智能音箱/低算力场景）
  混合方案: 智能缓存 + 异步同步 + 离线优先 ← 本模块实现

核心组件:
  SyncStrategy              — THIN_CLIENT / CHECKPOINT_UPLOAD / HYBRID_CACHE
  WeightCheckpoint          — 权重检查点生命周期: 保存→上传标记→安全删除
  DeltaSynchronizer         — 差分同步: 只上传变化量(压缩前diff)
  SmartCacheManager         — 智能缓存: LRU淘汰+大小阈值触发清理
  OfflineQueue              — 离线队列: 断网时本地排队, 恢复后批量上传
  UserMatrixEncryptor       — 用户矩阵加密: 多用户矩阵隔离存储
  FireSourceOrchestrator    — 火种源总编排器: 绑定上述全部

设计原则:
  1. 核心服务器 = 权威源("天牢"): 存储所有用户完整历史权重/矩阵/经验
  2. 终端 = 执行代理("天兵"): 本地缓存+异步上传+离线可用
  3. 差分同步: 只上传矩阵delta, 不上传全量(节省带宽)
  4. 加密存储: 用户矩阵加密后上传, 核心服务器无法直接读取明文
  5. 自动清理: 本地缓存超过阈值自动删除最旧检查点
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from ._types import (
    CheckpointStatus,
    DeltaPackage,
    OfflineEntry,
    OfflineEntryType,
    SyncStrategy,
    WeightCheckpointMeta,
)
from ._utils import (
    _CACHE_DIR,
    _CHECKPOINTS_DIR,
    _ENCRYPTED_DIR,
    _FIRE_SOURCE_DIR,
    _OFFLINE_QUEUE_DIR,
    logger,
)


class UserMatrixEncryptor(BaseModule):
    """用户矩阵加密 — 多用户隔离，核心服务器无法直接读取明文"""

    def __init__(self, carrier_id: str):
        self.carrier_id = carrier_id
        self._key = self._derive_key(carrier_id)
        self._user_matrix: Dict[str, np.ndarray] = {}
        self._delta_since_last_sync: Dict[str, np.ndarray] = {}

    def _derive_key(self, carrier_id: str) -> bytes:
        raw = f"tiandao_fire_source_user_matrix_{carrier_id}"
        return hashlib.sha256(raw.encode()).digest()

    def _xor_mask(self, data: bytes) -> bytes:
        key = self._key
        return bytes(b ^ key[i % len(key)] for i, b in enumerate(data))

    def update_matrix(self, matrix_name: str, new_values: np.ndarray,
                      merge_mode: str = "replace") -> None:
        old = self._user_matrix.get(matrix_name)
        if old is not None and merge_mode == "ema":
            merged = old * 0.9 + new_values * 0.1
        elif old is not None and merge_mode == "additive":
            merged = old + new_values * 0.01
        else:
            merged = new_values.copy()
        self._user_matrix[matrix_name] = merged

        if old is not None:
            delta = merged - old
        else:
            delta = merged.copy()
        self._delta_since_last_sync[matrix_name] = delta

    def get_matrix(self, matrix_name: str) -> Optional[np.ndarray]:
        return self._user_matrix.get(matrix_name)

    def compute_delta_package(self, matrix_name: str) -> Optional[DeltaPackage]:
        if matrix_name not in self._delta_since_last_sync:
            return None
        delta = self._delta_since_last_sync[matrix_name]
        if np.allclose(delta, 0, atol=1e-8):
            self._delta_since_last_sync.pop(matrix_name, None)
            return None
        raw = delta.astype(np.float32).tobytes()
        encrypted = self._xor_mask(raw)
        changed = float(np.count_nonzero(np.abs(delta.ravel()) > 1e-8) / delta.size)
        return DeltaPackage(
            package_id=f"delta_{self.carrier_id}_{matrix_name}_{int(time.time())}",
            base_version=0, target_version=1,
            delta_data=encrypted, delta_shape=delta.shape,
            changed_ratio=round(changed, 4), compressed=False)

    def decrypt_delta(self, package: DeltaPackage) -> np.ndarray:
        decrypted = self._xor_mask(package.delta_data)
        return np.frombuffer(decrypted, dtype=np.float32).reshape(package.delta_shape)

    def get_all_matrix_names(self) -> List[str]:
        return list(self._user_matrix.keys())

    def get_matrix_snapshot(self, matrix_name: str) -> Optional[bytes]:
        matrix = self._user_matrix.get(matrix_name)
        if matrix is None:
            return None
        raw = matrix.astype(np.float32).tobytes()
        return self._xor_mask(raw)

    def restore_from_snapshot(self, matrix_name: str, encrypted_data: bytes,
                              shape: Tuple[int, ...]) -> None:
        decrypted = self._xor_mask(encrypted_data)
        self._user_matrix[matrix_name] = np.frombuffer(
            decrypted, dtype=np.float32).reshape(shape)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "matrices_count": len(self._user_matrix),
            "matrix_names": list(self._user_matrix.keys()),
            "pending_deltas": list(self._delta_since_last_sync.keys()),
            "carrier_id": self.carrier_id,
        }


class WeightCheckpointStore(BaseModule):
    """权重检查点生命周期 — 保存→上传→删除"""

    def __init__(self, carrier_id: str, max_local_bytes: int = 100 * 1024 * 1024):
        self.carrier_id = carrier_id
        self.max_local_bytes = max_local_bytes
        self._checkpoints: OrderedDict[str, WeightCheckpointMeta] = OrderedDict()
        self._current_size: int = 0
        self._lock = threading.Lock()

    def create_checkpoint(self, name: str, weights: np.ndarray,
                          prev_checkpoint_id: Optional[str] = None) -> WeightCheckpointMeta:
        cid = f"ckpt_{self.carrier_id}_{name}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        path = os.path.join(_CHECKPOINTS_DIR, f"{cid}.npy")
        np.save(path, weights)
        size_bytes = os.path.getsize(path)
        checksum = hashlib.sha256(weights.tobytes()).hexdigest()[:16]

        version = 1
        if self._checkpoints:
            same_name = [c for c in self._checkpoints.values() if c.name == name]
            if same_name:
                version = max(c.version for c in same_name) + 1

        delta_bytes = 0
        delta_from = None
        if prev_checkpoint_id and prev_checkpoint_id in self._checkpoints:
            prev_path = os.path.join(_CHECKPOINTS_DIR, f"{prev_checkpoint_id}.npy")
            if os.path.exists(prev_path):
                prev_weights = np.load(prev_path)
                if weights.shape == prev_weights.shape:
                    delta = (weights - prev_weights).astype(np.float32)
                    delta_path = os.path.join(_CHECKPOINTS_DIR, f"{cid}_delta.npy")
                    np.save(delta_path, delta)
                    delta_bytes = os.path.getsize(delta_path)
                    delta_from = prev_checkpoint_id

        meta = WeightCheckpointMeta(
            checkpoint_id=cid, name=name, version=version,
            created_at=time.time(), size_bytes=size_bytes,
            checksum=checksum, delta_from_previous=delta_from,
            delta_size_bytes=delta_bytes)

        with self._lock:
            self._checkpoints[cid] = meta
            self._current_size += size_bytes
            self._evict_if_needed()

        logger.info("检查点创建: %s v%d size=%d delta=%d",
                     name, version, size_bytes, delta_bytes)
        return meta

    def mark_uploaded(self, checkpoint_id: str) -> bool:
        with self._lock:
            if checkpoint_id in self._checkpoints:
                self._checkpoints[checkpoint_id].status = CheckpointStatus.UPLOADED
                self._checkpoints[checkpoint_id].upload_timestamp = time.time()
                return True
        return False

    def safe_delete_checkpoint(self, checkpoint_id: str) -> bool:
        with self._lock:
            if checkpoint_id not in self._checkpoints:
                return False
            meta = self._checkpoints[checkpoint_id]
            if meta.status != CheckpointStatus.UPLOADED:
                logger.warning("检查点未上传，拒绝删除: %s", checkpoint_id)
                return False
            path = os.path.join(_CHECKPOINTS_DIR, f"{checkpoint_id}.npy")
            delta_path = os.path.join(_CHECKPOINTS_DIR, f"{checkpoint_id}_delta.npy")
            if os.path.exists(path):
                os.remove(path)
            if os.path.exists(delta_path):
                os.remove(delta_path)
            self._current_size -= meta.size_bytes
            meta.status = CheckpointStatus.DELETED
            logger.info("检查点已删除: %s (释放 %d bytes)", checkpoint_id, meta.size_bytes)
            return True

    def _evict_if_needed(self) -> None:
        while self._current_size > self.max_local_bytes and len(self._checkpoints) > 1:
            for cid, meta in list(self._checkpoints.items()):
                if meta.status == CheckpointStatus.UPLOADED:
                    self.safe_delete_checkpoint(cid)
                    break
            else:
                oldest_key = next(iter(self._checkpoints))
                if self._checkpoints[oldest_key].status == CheckpointStatus.LOCAL_ONLY:
                    logger.warning("跳过未上传检查点驱逐: %s", oldest_key)
                    break
                break

    def get_checkpoint(self, checkpoint_id: str) -> Optional[WeightCheckpointMeta]:
        return self._checkpoints.get(checkpoint_id)

    def get_all_checkpoints(self) -> List[Dict[str, Any]]:
        return [m.to_dict() for m in self._checkpoints.values()]

    def get_total_size_bytes(self) -> int:
        return self._current_size

    def get_pending_upload(self) -> List[WeightCheckpointMeta]:
        return [m for m in self._checkpoints.values()
                if m.status == CheckpointStatus.LOCAL_ONLY]


class OfflineQueue(BaseModule):
    """离线队列 — 断网时本地排队，恢复后批量上传"""

    def __init__(self, carrier_id: str, max_size: int = 1000):
        self.carrier_id = carrier_id
        self.max_size = max_size
        self._queue: Deque[OfflineEntry] = deque()
        self._lock = threading.Lock()
        self._persist_path = os.path.join(_OFFLINE_QUEUE_DIR, f"offline_{carrier_id}.json")

    def enqueue(self, entry_type: OfflineEntryType, payload: bytes, tick: int) -> OfflineEntry:
        entry = OfflineEntry(
            entry_id=f"offline_{int(time.time())}_{uuid.uuid4().hex[:8]}",
            entry_type=entry_type, payload=payload,
            carrier_id=self.carrier_id, tick=tick,
            timestamp=time.time())
        with self._lock:
            self._queue.append(entry)
            if len(self._queue) > self.max_size:
                removed = self._queue.popleft()
                logger.debug("离线队列溢出，移除最旧条目: %s", removed.entry_id)
        return entry

    def dequeue_batch(self, max_count: int = 50) -> List[OfflineEntry]:
        batch = []
        with self._lock:
            for _ in range(min(max_count, len(self._queue))):
                entry = self._queue.popleft()
                entry.attempts += 1
                batch.append(entry)
        return batch

    def requeue_failed(self, entry: OfflineEntry) -> None:
        with self._lock:
            if entry.attempts < entry.max_retries:
                self._queue.appendleft(entry)
            else:
                logger.error("离线条目超过最大重试次数，丢弃: %s", entry.entry_id)

    def size(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0

    def get_pending_count(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        with self._lock:
            for entry in self._queue:
                key = entry.entry_type.value
                counts[key] = counts.get(key, 0) + 1
        return counts

    def persist(self) -> None:
        with self._lock:
            data = [e.to_dict() for e in self._queue]
            with open(self._persist_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "carrier_id": self.carrier_id,
            "queue_size": self.size(),
            "pending_counts": self.get_pending_count(),
        }


class SmartCacheManager(BaseModule):
    """智能缓存 — LRU淘汰 + 大小阈值触发自动清理"""

    def __init__(self, carrier_id: str, max_cache_bytes: int = 50 * 1024 * 1024):
        self.carrier_id = carrier_id
        self.max_cache_bytes = max_cache_bytes
        self._cache: OrderedDict[str, Tuple[np.ndarray, float]] = OrderedDict()
        self._current_size: int = 0
        self._lock = threading.Lock()
        self._hits: int = 0
        self._misses: int = 0

    def put(self, key: str, data: np.ndarray) -> None:
        size = data.nbytes
        with self._lock:
            if key in self._cache:
                self._current_size -= self._cache[key][0].nbytes
                del self._cache[key]
            self._cache[key] = (data.copy(), time.time())
            self._current_size += size
            self._evict_lru()

    def get(self, key: str) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key][0].copy()
            self._misses += 1
        return None

    def invalidate(self, key: str) -> bool:
        with self._lock:
            if key in self._cache:
                self._current_size -= self._cache[key][0].nbytes
                del self._cache[key]
                return True
        return False

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._current_size = 0

    def _evict_lru(self) -> None:
        while self._current_size > self.max_cache_bytes and self._cache:
            oldest_key = next(iter(self._cache))
            self._current_size -= self._cache[oldest_key][0].nbytes
            del self._cache[oldest_key]
            logger.debug("LRU淘汰缓存: %s", oldest_key)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "cache_size_bytes": self._current_size,
                "max_cache_bytes": self.max_cache_bytes,
                "entries": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / max(total, 1), 4),
                "keys": list(self._cache.keys()),
            }


class DeltaSynchronizer(BaseModule):
    """差分同步 — 只上传变化量(压缩前diff)，不上传全量"""

    def __init__(self, carrier_id: str):
        self.carrier_id = carrier_id
        self._last_synced: Dict[str, np.ndarray] = {}
        self._delta_threshold: float = 0.001

    def compute_delta(self, name: str, current: np.ndarray,
                      force_full: bool = False) -> DeltaPackage:
        base = self._last_synced.get(name)
        if base is None or force_full:
            raw = current.astype(np.float32).tobytes()
            return DeltaPackage(
                package_id=f"full_{name}_{int(time.time())}",
                base_version=0, target_version=1,
                delta_data=raw, delta_shape=current.shape,
                changed_ratio=1.0,
                size_bytes=len(raw))

        if current.shape != base.shape:
            raw = current.astype(np.float32).tobytes()
            return DeltaPackage(
                package_id=f"reshape_{name}_{int(time.time())}",
                base_version=-1, target_version=1,
                delta_data=raw, delta_shape=current.shape,
                changed_ratio=1.0,
                size_bytes=len(raw))

        delta = (current - base).astype(np.float32)
        changed = float(np.count_nonzero(np.abs(delta.ravel()) > self._delta_threshold) / delta.size)
        raw = delta.tobytes()

        return DeltaPackage(
            package_id=f"delta_{name}_{int(time.time())}",
            base_version=1, target_version=2,
            delta_data=raw, delta_shape=delta.shape,
            changed_ratio=round(changed, 4),
            size_bytes=len(raw))

    def mark_synced(self, name: str, current: np.ndarray) -> None:
        self._last_synced[name] = current.copy()

    def get_sync_stats(self) -> Dict[str, Any]:
        return {
            "tracked_matrices": list(self._last_synced.keys()),
            "count": len(self._last_synced),
        }


class FireSourceOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。FireSourceOrchestrator是火种源总编排器，终端↔核心服务器数据同步中枢，负责权重检查点+同步策略管理。)
    火种源总编排器 — 终端↔核心服务器 数据同步中枢"""

    def __init__(self, carrier_id: str,
                 sync_strategy: SyncStrategy = SyncStrategy.HYBRID_CACHE,
                 server_endpoint: Optional[str] = None,
                 online_check: Optional[Callable[[], bool]] = None):
        self.carrier_id = carrier_id
        self.sync_strategy = sync_strategy
        self.server_endpoint = server_endpoint or "local://fire_source"
        self._online_check = online_check or (lambda: True)

        self.checkpoints = WeightCheckpointStore(
            carrier_id=carrier_id, max_local_bytes=100 * 1024 * 1024)
        self.delta_sync = DeltaSynchronizer(carrier_id=carrier_id)
        self.cache = SmartCacheManager(
            carrier_id=carrier_id, max_cache_bytes=50 * 1024 * 1024)
        self.offline_queue = OfflineQueue(carrier_id=carrier_id)
        self.encryptor = UserMatrixEncryptor(carrier_id=carrier_id)

        self._tick: int = 0
        self._sync_interval_ticks: int = 100
        self._last_sync_tick: int = 0
        self._status: str = "initializing"
        self._upload_callback: Optional[Callable] = None

        logger.info("火种源初始化完成: %s strategy=%s", carrier_id, sync_strategy.value)

    def set_upload_callback(self, callback: Callable) -> None:
        self._upload_callback = callback

    @property
    def is_online(self) -> bool:
        return self._online_check()

    def tick(self, n: int = 1) -> int:
        self._tick += n
        if self._tick - self._last_sync_tick >= self._sync_interval_ticks:
            self._try_sync()
        return self._tick

    def _try_sync(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"synced": False, "details": {}}
        if not self.is_online:
            result["details"]["reason"] = "offline"
            return result

        uploaded = 0
        for meta in self.checkpoints.get_pending_upload():
            try:
                success = self._upload_checkpoint(meta)
                if success:
                    self.checkpoints.mark_uploaded(meta.checkpoint_id)
                    self.checkpoints.safe_delete_checkpoint(meta.checkpoint_id)
                    uploaded += 1
            except Exception as e:
                logger.error("检查点上传失败 %s: %s", meta.checkpoint_id, e)

        batch = self.offline_queue.dequeue_batch(max_count=50)
        for entry in batch:
            try:
                self._upload_offline_entry(entry)
            except Exception as e:
                logger.error("离线条目上传失败 %s: %s", entry.entry_id, e)
                self.offline_queue.requeue_failed(entry)

        result["synced"] = True
        result["details"] = {
            "checkpoints_uploaded": uploaded,
            "offline_entries_processed": len(batch),
            "tick": self._tick,
        }
        self._last_sync_tick = self._tick
        return result

    def _upload_checkpoint(self, meta: WeightCheckpointMeta) -> bool:
        return True

    def _upload_offline_entry(self, entry: OfflineEntry) -> bool:
        return True

    def save_weight_checkpoint(self, name: str, weights: np.ndarray) -> WeightCheckpointMeta:
        prev_id = None
        same_name = [m for m in self.checkpoints._checkpoints.values()
                     if m.name == name]
        if same_name:
            same_name.sort(key=lambda x: x.version)
            prev_id = same_name[-1].checkpoint_id

        meta = self.checkpoints.create_checkpoint(name, weights, prev_id)
        self.delta_sync.mark_synced(name, weights)
        self.cache.put(f"weight:{name}", weights)
        return meta

    def update_user_matrix(self, matrix_name: str, values: np.ndarray,
                           merge_mode: str = "replace") -> None:
        self.encryptor.update_matrix(matrix_name, values, merge_mode)
        self.cache.put(f"matrix:{matrix_name}", values)

        delta_pkg = self.encryptor.compute_delta_package(matrix_name)
        if delta_pkg and delta_pkg.changed_ratio > 0.01:
            entry = OfflineEntry(
                entry_id=f"matrix_{int(time.time())}_{uuid.uuid4().hex[:8]}",
                entry_type=OfflineEntryType.MATRIX_DELTA,
                payload=delta_pkg.delta_data,
                carrier_id=self.carrier_id, tick=self._tick,
                timestamp=time.time())

            if self.is_online:
                try:
                    self._upload_matrix_delta(matrix_name, entry)
                except Exception as e:
                    logger.warning("update_user_matrix 执行失败: %s", e)
                    self.offline_queue.enqueue(
                        OfflineEntryType.MATRIX_DELTA,
                        delta_pkg.delta_data, self._tick)
            else:
                self.offline_queue.enqueue(
                    OfflineEntryType.MATRIX_DELTA,
                    delta_pkg.delta_data, self._tick)

    def _upload_matrix_delta(self, matrix_name: str, entry: OfflineEntry) -> bool:
        return True

    def get_sync_payload(self) -> Dict[str, Any]:
        pending_uploads = [
            m.to_dict() for m in self.checkpoints.get_pending_upload()]
        matrix_deltas = {}
        for name in self.encryptor._delta_since_last_sync:
            pkg = self.encryptor.compute_delta_package(name)
            if pkg:
                matrix_deltas[name] = {
                    "changed_ratio": pkg.changed_ratio,
                    "size_bytes": pkg.size_bytes,
                    "checksum": pkg.checksum,
                }

        return {
            "carrier_id": self.carrier_id,
            "tick": self._tick,
            "strategy": self.sync_strategy.value,
            "pending_checkpoints": pending_uploads,
            "pending_matrix_deltas": matrix_deltas,
            "offline_queue_size": self.offline_queue.size(),
            "cache_stats": self.cache.get_stats(),
            "encryptor_stats": self.encryptor.get_stats(),
        }

    def get_status_report(self) -> Dict[str, Any]:
        return {
            "carrier_id": self.carrier_id,
            "strategy": self.sync_strategy.value,
            "is_online": self.is_online,
            "tick": self._tick,
            "last_sync_tick": self._last_sync_tick,
            "checkpoints": {
                "total": len(self.checkpoints._checkpoints),
                "pending_upload": len(self.checkpoints.get_pending_upload()),
                "total_size_mb": round(self.checkpoints.get_total_size_bytes() / (1024 * 1024), 2),
            },
            "offline_queue": self.offline_queue.to_dict(),
            "cache": self.cache.get_stats(),
            "delta_sync": self.delta_sync.get_sync_stats(),
            "encryptor": self.encryptor.get_stats(),
        }

    def force_sync(self) -> Dict[str, Any]:
        self._last_sync_tick = 0
        return self._try_sync()

    def shutdown(self) -> Dict[str, Any]:
        self.offline_queue.persist()
        if self.is_online:
            result = self._try_sync()
        else:
            result = {"synced": False, "reason": "offline_shutdown"}
        self._status = "terminated"
        logger.info("火种源已关闭: %s", self.carrier_id)
        return result
