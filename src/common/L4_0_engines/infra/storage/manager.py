# -*- coding: utf-8 -*-
"""
StorageManager — 统一存储管理器

原子写 + 自动分片(≤500MB) + 版本快照 + 元数据索引。
所有 KG/权重/经验池/参数文件通过此接口落地。

灵感: another 的 backup/shards 模式 + Tiandao backup 分片系统

用法:
  mgr = StorageManager(base_dir="data")
  mgr.save_json("kg_snapshots", kg_data, versioned=True)
  mgr.save_tensor("data/weights/yolo_conf", tensor, shard_mb=500)
  mgr.list_snapshots("kg_snapshots")
  mgr.restore_snapshot("kg_snapshots", "20260605_120000")
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import json
import logging
import os
import shutil
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("StorageManager")


# ═══════════════════════════════════════════════════════════════
# 核心
# ═══════════════════════════════════════════════════════════════

class StorageManager(BaseModule):
    """统一存储 — 原子写 + 分片 + 版本快照"""

    MAX_SNAPSHOTS = 10  # 每类保留最近版本数

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))))),
                "data")
        self.base_dir = base_dir
        self._lock = threading.Lock()
        os.makedirs(base_dir, exist_ok=True)

    # ── 原子写入 ─────────────────────────────────────────────

    def _atomic_write(self, filepath: str, write_fn) -> str:
        """原子写: 写临时文件 → 成功→改名"""
        d = os.path.dirname(filepath)
        os.makedirs(d, exist_ok=True)

        tmp = filepath + ".tmp.%d" % os.getpid()
        try:
            with self._lock:
                write_fn(tmp)
                if os.path.exists(filepath):
                    os.remove(filepath)
                os.rename(tmp, filepath)
            return filepath
        except Exception as e:
            logger.warning("_atomic_write 执行失败: %s", e)
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    # ── JSON 保存/加载 ─────────────────────────────────────────

    def save_json(self, subdir: str, name: str, data: Any,
                   versioned: bool = False) -> str:
        filepath = os.path.join(self.base_dir, subdir, name)
        if not filepath.endswith(".json"):
            filepath += ".json"

        def _write(p):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)

        path = self._atomic_write(filepath, _write)

        if versioned:
            self._save_snapshot(subdir, name, path)

        return path

    def load_json(self, subdir: str, name: str) -> Optional[Any]:
        filepath = os.path.join(self.base_dir, subdir, name)
        if not filepath.endswith(".json"):
            filepath += ".json"
        if not os.path.exists(filepath):
            return None
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    # ── Tensor 保存/加载 (np.ndarray) ──────────────────────────

    def save_tensor(self, subdir: str, name: str,
                     tensor: np.ndarray,
                     shard_mb: int = 500) -> str:
        """保存 tensor — 自动分片 (≤shard_mb MB)"""
        filepath = os.path.join(self.base_dir, subdir, name)
        if not filepath.endswith(".npy"):
            filepath += ".npy"
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        size_mb = tensor.nbytes / (1024 * 1024)
        if size_mb <= shard_mb:
            with self._lock:
                np.save(filepath, tensor)
            return filepath

        # 分片
        base_noext = filepath.replace(".npy", "")
        max_per_shard = (shard_mb * 1024 * 1024) // tensor.itemsize
        n_shards = int(np.ceil(tensor.size / max_per_shard))

        with self._lock:
            for i in range(n_shards):
                start = i * max_per_shard
                end = min((i + 1) * max_per_shard, tensor.size)
                shard_path = "%s_part%d.npy" % (base_noext, i)
                np.save(shard_path, tensor.flatten()[start:end])

            meta = {"num_shards": n_shards, "shape": list(tensor.shape),
                     "dtype": str(tensor.dtype), "original_size_mb": round(size_mb, 2)}
            meta_path = base_noext + "_meta.json"
            with open(meta_path, "w") as f:
                json.dump(meta, f)

        return filepath

    def load_tensor(self, subdir: str, name: str) -> Optional[np.ndarray]:
        filepath = os.path.join(self.base_dir, subdir, name)
        if not filepath.endswith(".npy"):
            filepath += ".npy"
        base_noext = filepath.replace(".npy", "")
        meta_path = base_noext + "_meta.json"

        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            parts = []
            for i in range(meta["num_shards"]):
                shard_path = "%s_part%d.npy" % (base_noext, i)
                parts.append(np.load(shard_path))
            return np.concatenate(parts).reshape(meta["shape"])

        if os.path.exists(filepath):
            return np.load(filepath)
        return None

    # ── 版本快照 ───────────────────────────────────────────────

    def _snapshot_dir(self, subdir: str) -> str:
        return os.path.join(self.base_dir, "snapshots", subdir)

    def _snapshot_index(self, subdir: str) -> str:
        return os.path.join(self._snapshot_dir(subdir), "_index.json")

    def _save_snapshot(self, subdir: str, name: str, source_path: str):
        snap_dir = self._snapshot_dir(subdir)
        os.makedirs(snap_dir, exist_ok=True)

        ts = time.strftime("%Y%m%d_%H%M%S")
        snap_name = "%s_%s" % (ts, name.replace("/", "_"))
        snap_path = os.path.join(snap_dir, snap_name)

        if source_path.endswith(".json"):
            shutil.copy2(source_path, snap_path + ".json")
        elif source_path.endswith(".npy"):
            shutil.copy2(source_path, snap_path + ".npy")

        # 更新索引
        index = []
        idx_path = self._snapshot_index(subdir)
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                index = json.load(f)

        index.append({"timestamp": ts, "name": snap_name})
        index = sorted(index, key=lambda x: x["timestamp"], reverse=True)[
            :self.MAX_SNAPSHOTS]

        with open(idx_path, "w") as f:
            json.dump(index, f, indent=2)

        logger.info("快照: %s → %s (%d/%d)", name, snap_name,
                      len(index), self.MAX_SNAPSHOTS)

    def list_snapshots(self, subdir: str) -> List[Dict[str, str]]:
        idx_path = self._snapshot_index(subdir)
        if not os.path.exists(idx_path):
            return []
        with open(idx_path, "r") as f:
            return json.load(f)

    def restore_snapshot(self, subdir: str, ts_name: str) -> Optional[str]:
        snaps = self.list_snapshots(subdir)
        snap = next((s for s in snaps if s["timestamp"].startswith(ts_name)),
                     None)
        if not snap:
            return None

        src = os.path.join(self._snapshot_dir(subdir), snap["name"])
        dst = os.path.join(self.base_dir, subdir)

        for ext in [".json", ".npy"]:
            s = src + ext
            if os.path.exists(s):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(s, dst + ext)
                return dst
        return None

    def prune_snapshots(self, subdir: str, keep: int = 5):
        snaps = self.list_snapshots(subdir)
        for s in snaps[keep:]:
            p = os.path.join(self._snapshot_dir(subdir), s["name"])
            for ext in [".json", ".npy"]:
                if os.path.exists(p + ext):
                    os.remove(p + ext)
        # 更新索引
        snaps = snaps[:keep]
        with open(self._snapshot_index(subdir), "w") as f:
            json.dump(snaps, f, indent=2)

    # ── 统计 ──────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        stats = {"base_dir": self.base_dir}
        try:
            stats["total_size_mb"] = round(
                sum(os.path.getsize(os.path.join(r, f))
                    for r, _, files in os.walk(self.base_dir)
                    for f in files) / (1024 * 1024), 1)
        except Exception as e:
            logger.warning("get_stats 执行失败: %s", e)
            stats["total_size_mb"] = 0
        return stats


__all__ = ["StorageManager"]

