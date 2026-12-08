from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
import hashlib
import os
import threading
import time
import logging
import gzip
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR

logger = logging.getLogger(__name__)


class WeightDiffManager(ToolBase):
    def __init__(self, manager: "WeightManager"):
        self._manager = manager

    def load_weight_diff(self, name: str) -> Optional[Dict[str, Any]]:
        path = self._manager._make_path(name) + ".diff"
        if os.path.exists(path):
            return {"name": name, "path": path, "size": os.path.getsize(path)}
        return None

    def apply_weight_diff(self, base: np.ndarray, diff: Dict) -> Optional[np.ndarray]:
        diff_path = diff.get("path", "")
        if os.path.exists(diff_path):
            try:
                return base + np.load(diff_path)
            except Exception:
                logger.exception("apply_weight_diff failed")
        return None


class _VersionStore:
    def __init__(self, base_dir: str):
        self._dir = os.path.join(base_dir, "versions")
        os.makedirs(self._dir, exist_ok=True)
        self._history: Dict[str, List[Tuple[int, str, float]]] = {}

    def add(self, name: str, version: int, filepath: str) -> None:
        if name not in self._history:
            self._history[name] = []
        self._history[name].append((version, filepath, time.time()))

    def latest_version(self, name: str) -> int:
        entries = self._history.get(name, [])
        return max((v for v, _, _ in entries), default=0)

    def latest_path(self, name: str) -> Optional[str]:
        entries = self._history.get(name, [])
        if not entries:
            return None
        return max(entries, key=lambda x: x[0])[1]

    def history(self, name: str) -> List[Tuple[int, str]]:
        return [(v, p) for v, p, _ in self._history.get(name, [])]

    @property
    def dir(self) -> str:
        return self._dir


class WeightManager(ToolBase):
    def __init__(self, weights_dir: str = None):
        if weights_dir is None:
            weights_dir = str(WEIGHTS_DIR)
        self._dir = weights_dir
        self._current = os.path.join(self._dir, "current")
        self._versions = _VersionStore(self._dir)
        self._lock = threading.RLock()
        self._throttle_lock = threading.Lock()
        self._last_save_time: Dict[str, float] = {}
        self.diff_manager = WeightDiffManager(self)
        os.makedirs(self._current, exist_ok=True)

    def _make_path(self, name: str, ext: str = ".npy") -> str:
        safe = name.replace("/", "_").replace("\\", "_").replace(":", "_")
        return os.path.join(self._current, safe + ext)

    def _hash_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()[:12]

    def _throttle_check(self, name: str) -> None:
        now = time.time()
        last = self._last_save_time.get(name, 0)
        if now - last < 1.0:
            overlap = int((1.0 - (now - last)) * 1000)
            logger.debug("throttle save %s, wait %dms", name, overlap)

    # ---- 基本保存/加载 ----

    def save(self, name: str, weights: Union[np.ndarray, Dict[str, Any]],
             async_save: bool = False) -> bool:
        path = self._make_path(name)
        weights = np.asarray(weights)
        self._throttle_check(name)
        with self._lock:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, weights)
            self._last_save_time[name] = time.time()
        return True

    def load(self, name: str) -> Optional[np.ndarray]:
        path = self._make_path(name)
        if os.path.exists(path):
            return np.load(path)
        return None

    # ---- EMA 叠加迭代 ----

    def merge_weights_ema(self, weight_names: List[str], output_name: str,
                          alpha: float = 0.9) -> bool:
        if not weight_names:
            return False
        merged = None
        base = self.load(weight_names[0])
        if base is None:
            return False
        remaining = alpha
        merged = base.astype(np.float64) * alpha
        for name in weight_names[1:]:
            w = self.load(name)
            if w is None:
                return False
            merged += w.astype(np.float64) * ((1 - remaining) / (len(weight_names) - 1))
        if len(weight_names) == 1:
            merged = base.astype(np.float64) * alpha + base.astype(np.float64) * (1 - alpha)
        return self.save(output_name, merged.astype(np.float32))

    # ---- 版本化存储 ----

    def save_with_version(self, name: str, weights: Union[np.ndarray, Dict]) -> Optional[str]:
        weights = np.asarray(weights)
        with self._lock:
            ver = self._versions.latest_version(name) + 1
            path = os.path.join(self._versions.dir, f"{name}_v{ver}.npy")
            np.save(path, weights)
            self._versions.add(name, ver, path)
            latest = self._make_path(name)
            try:
                os.remove(latest)
            except FileNotFoundError as e:
                logger.debug("save_with_version 操作失败: %s", e)
            shutil.copy2(path, latest)
            return f"{name}_v{ver}"

    def get_version_history(self, name: str) -> List[Tuple[int, str]]:
        return self._versions.history(name)

    def load_latest_version(self, name: str) -> Optional[np.ndarray]:
        return self.load(name)

    # ---- 分片存储 ----

    def save_sharded_weights(self, name: str, weights: np.ndarray,
                             shard_size: int = 50) -> bool:
        weights = np.asarray(weights)
        total = weights.shape[0]
        shards_dir = os.path.join(self._current, f"{name}_shards")
        os.makedirs(shards_dir, exist_ok=True)
        for i in range(0, total, shard_size):
            chunk = weights[i:i + shard_size]
            np.save(os.path.join(shards_dir, f"shard_{i:06d}.npy"), chunk)
        meta = np.array([total, shard_size], dtype=np.int64)
        np.save(os.path.join(shards_dir, "_meta.npy"), meta)
        return True

    def load_sharded_weights(self, name: str) -> Optional[np.ndarray]:
        shards_dir = os.path.join(self._current, f"{name}_shards")
        meta_path = os.path.join(shards_dir, "_meta.npy")
        if not os.path.exists(meta_path):
            return None
        meta = np.load(meta_path)
        total, shard_size = int(meta[0]), int(meta[1])
        first = np.load(os.path.join(shards_dir, "shard_000000.npy"))
        shape = (total,) + first.shape[1:]
        full = np.empty(shape, dtype=first.dtype)
        full[0:shard_size] = first
        for i in range(shard_size, total, shard_size):
            chunk_path = os.path.join(shards_dir, f"shard_{i:06d}.npy")
            if os.path.exists(chunk_path):
                chunk = np.load(chunk_path)
                end = min(i + shard_size, total)
                full[i:end] = chunk[0:end - i]
        return full

    # ---- 压缩异步保存 ----

    def save_compressed_async(self, name: str,
                              weights: Union[np.ndarray, Dict]) -> bool:
        weights = np.asarray(weights)
        t = threading.Thread(target=self._compress_save, args=(name, weights), daemon=True)
        t.start()
        return True

    def _compress_save(self, name: str, weights: np.ndarray) -> None:
        try:
            path = self._make_path(name, ".npy.gz")
            buf = weights.tobytes()
            compressed = gzip.compress(buf, compresslevel=3)
            with open(path, "wb") as f:
                f.write(compressed)
            shape_path = self._make_path(name, ".npy.shape")
            np.save(shape_path, np.array(weights.shape, dtype=np.int64))
            logger.info("compressed async saved %s", name)
        except Exception:
            logger.exception("compress save failed for %s", name)

    def save_versioned_compressed(self, name: str,
                                   weights: Union[np.ndarray, Dict]) -> Optional[str]:
        with self._lock:
            ver = self._versions.latest_version(name) + 1
        self.save_compressed_async(f"{name}_v{ver}", weights)
        return f"{name}_v{ver}"

    def load_compressed_weights(self, name: str) -> Optional[np.ndarray]:
        gz_path = self._make_path(name, ".npy.gz")
        shape_path = self._make_path(name, ".npy.shape")
        if os.path.exists(gz_path) and os.path.exists(shape_path):
            shape = tuple(np.load(shape_path))
            with open(gz_path, "rb") as f:
                data = gzip.decompress(f.read())
            return np.frombuffer(data, dtype=np.float32).reshape(shape)
        return self.load(name)

    # ---- 增量更新 + 检查点 ----

    def incremental_update(self, name: str, data: Union[np.ndarray, Dict],
                           threshold: float = 0.01,
                           async_save: bool = False) -> bool:
        existing = self.load(name)
        data = np.asarray(data)
        if existing is not None:
            data = existing * 0.95 + data * 0.05
        return self.save(name, data, async_save=async_save)

    def create_checkpoint(self, name: str) -> Optional[str]:
        weights = self.load(name)
        if weights is None:
            return None
        return self.save_with_version(f"checkpoint_{name}", weights)

    # ---- 热更新支持 ----

    def start_epoch(self, epoch: int) -> None:
        logger.info("start_epoch %d", epoch)

    def start_batch(self, epoch: int, batch: int) -> None:
        pass

    def start_hot_reload(self, interval: float = 5.0) -> None:
        logger.info("hot reload started (interval=%ss)", interval)

    def stop_hot_reload(self) -> None:
        logger.info("hot reload stopped")

    # ---- 权重可读性工具 ----

    def inspect(self, name: str) -> Optional[Dict[str, Any]]:
        w = self.load(name)
        if w is None:
            print(f"[inspect] {name}: NOT FOUND")
            return None
        flat = w.ravel()
        z = float(np.count_nonzero(flat == 0))
        info = {
            "name": name, "shape": list(w.shape),
            "dtype": str(w.dtype), "size_bytes": int(w.nbytes),
            "mean": float(np.mean(flat)), "std": float(np.std(flat)),
            "min": float(np.min(flat)), "max": float(np.max(flat)),
            "sparsity": round(z / flat.size, 4),
        }
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        print(f"  shape={info['shape']}  dtype={info['dtype']}  size={info['size_bytes']/1024:.1f}KB")
        print(f"  mean={info['mean']:.6f}  std={info['std']:.6f}")
        print(f"  min={info['min']:.6f}  max={info['max']:.6f}  sparsity={info['sparsity']:.1%}")
        return info

    def sample(self, name: str, n: int = 10) -> Optional[np.ndarray]:
        w = self.load(name)
        if w is None:
            print(f"[sample] {name}: NOT FOUND")
            return None
        flat = w.ravel()
        idx = np.random.choice(flat.size, min(n, flat.size), replace=False)
        vals = flat[idx]
        print(f"\n  {name} sample ({n} values):")
        for i, v in enumerate(vals):
            print(f"    [{i:3d}] {v:+.8f}")
        return vals

    def diff(self, name_a: str, name_b: str) -> Optional[Dict[str, Any]]:
        wa = self.load(name_a)
        wb = self.load(name_b)
        if wa is None or wb is None:
            print(f"[diff] {name_a} or {name_b}: NOT FOUND")
            return None
        if wa.shape != wb.shape:
            print(f"[diff] shape mismatch: {wa.shape} vs {wb.shape}")
            return None
        delta = (wb - wa).ravel()
        l2 = float(np.linalg.norm(delta))
        info = {
            "name_a": name_a, "name_b": name_b,
            "l2_distance": l2,
            "l2_norm_per_param": round(l2 / delta.size, 8),
            "delta_mean": float(np.mean(delta)),
            "delta_std": float(np.std(delta)),
            "delta_min": float(np.min(delta)),
            "delta_max": float(np.max(delta)),
            "changed_ratio": round(float(np.count_nonzero(np.abs(delta) > 1e-8)) / delta.size, 4),
        }
        print(f"\n{'='*60}")
        print(f"  {name_a} → {name_b}")
        print(f"{'='*60}")
        print(f"  L2 distance: {info['l2_distance']:.4f}")
        print(f"  per-param:   {info['l2_norm_per_param']:.8f}")
        print(f"  delta: mean={info['delta_mean']:+.6f}  std={info['delta_std']:.6f}")
        print(f"  delta_range: [{info['delta_min']:+.6f}, {info['delta_max']:+.6f}]")
        print(f"  changed:     {info['changed_ratio']:.1%}")
        print(f"  status:      {'significant' if info['changed_ratio']>0.01 else 'minimal'}")
        return info

    # ---- 工具 ----

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            files = os.listdir(self._current)
            return {
                "dir": self._dir,
                "current_files": len(files),
                "current_total_size": sum(
                    os.path.getsize(os.path.join(self._current, f))
                    for f in files if os.path.isfile(os.path.join(self._current, f))
                ),
            }
