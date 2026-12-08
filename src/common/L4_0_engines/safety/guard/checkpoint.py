from common.L3_0_base import BaseModule
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L1_0_definitions.types.safety.guard_checkpoint_types import CheckpointSnapshot
# -*- coding: utf-8 -*-
"""检查点守卫 — 自动快照 + 异常回滚 + 版本轮转

对应风险: 参数熔断恢复

机制:
  1. 每次正常更新后 → 自动保存快照 (最近 N 个)
  2. WeightGuard 连续异常 ≥5 次 → 触发回滚
  3. 回滚 = 加载最近正常版本的权重 + 丢弃异常权重
  4. 版本轮转: 只保留最近 K 个快照, 旧版本自动清理

与已有模块的关系:
  - 复用 core/backup/checkpoint_manager.py 的 manifest 校验
  - 复用 WeightGuard 的 needs_rollback() 信号
"""

import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import shutil
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("CheckpointGuard")


class CheckpointGuard(BaseModule):
    """自动保存 + 异常回滚

    用法:
      ckpt = CheckpointGuard("data/checkpoints/guard", max_snapshots=10)

      # 每次成功更新后保存
      ckpt.save(weights, step=1000)

      # 检测到异常 → 回滚
      if weight_guard.needs_rollback():
          recovered = ckpt.rollback()
    """

    def __init__(self, base_dir: str = path_canon.canonicalize("data/checkpoints/guard"),
                  max_snapshots: int = 10):
        self._dir = Path(base_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._max_snapshots = max_snapshots
        self._snapshots: OrderedDict[str, CheckpointSnapshot] = OrderedDict()
        self._rollback_count = 0
        self._save_count = 0
        self._load_existing()

    def save(self, weights: Dict[str, np.ndarray],
              step: int = 0, metadata: dict = None) -> str:
        """保存当前权重快照

        Returns:
            snapshot_id (如 'step_001000_20260606_211500')
        """
        ts = time.strftime("%Y%m%d_%H%M%S")
        snapshot_id = f"step_{step:06d}_{ts}"

        snap_dir = self._dir / snapshot_id
        snap_dir.mkdir(parents=True, exist_ok=True)

        manifest = {}
        for name, arr in sorted(weights.items()):
            safe = name.replace("/", "_").replace("\\", "_")
            fname = f"{safe}.npy"
            fpath = snap_dir / fname
            np.save(str(fpath), arr)

            h = hashlib.sha256(arr.tobytes()).hexdigest()[:12]
            manifest[name] = {
                "file": fname,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "hash": h,
                "size_mb": round(arr.nbytes / 1e6, 3),
            }

        with open(snap_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump({
                "snapshot_id": snapshot_id,
                "step": step,
                "timestamp": time.time(),
                "timestamp_iso": ts,
                "file_count": len(manifest),
                "metadata": metadata or {},
                "files": manifest,
            }, f, indent=2, ensure_ascii=False)

        total_mb = sum(m["size_mb"] for m in manifest.values())
        self._snapshots[snapshot_id] = CheckpointSnapshot(
            snapshot_id=snapshot_id,
            weights={k: v.copy() for k, v in weights.items()},
            version=self._save_count,
        )
        self._save_count += 1

        if len(self._snapshots) > self._max_snapshots:
            oldest_id, _ = self._snapshots.popitem(last=False)
            oldest_dir = self._dir / oldest_id
            if oldest_dir.exists():
                shutil.rmtree(str(oldest_dir))

        logger.info("检查点已保存: %s (%d文件, %.1fMB) [%d/%d]",
                      snapshot_id, len(manifest), total_mb,
                      len(self._snapshots), self._max_snapshots)
        return snapshot_id

    def load(self, snapshot_id: str) -> Optional[Dict[str, np.ndarray]]:
        """加载指定快照"""
        snap_dir = self._dir / snapshot_id
        mp = snap_dir / "manifest.json"
        if not mp.exists():
            return None

        with open(mp, "r") as f:
            manifest = json.load(f)

        loaded = {}
        for name, entry in manifest.get("files", {}).items():
            fpath = snap_dir / entry["file"]
            if fpath.exists():
                try:
                    arr = np.load(str(fpath))
                    loaded[name] = arr
                except Exception as e:
                    logger.debug("load 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("guard").debug('skip: %s', traceback.format_exc()[-120:])
        return loaded

    def rollback(self) -> Tuple[Optional[Dict[str, np.ndarray]], str]:
        """回滚到最近正常快照

        Returns:
            (recovered_weights, snapshot_id)
            (None, error_msg) if no snapshot available
        """
        self._rollback_count += 1

        snapshot_ids = list(self._snapshots.keys())
        if not snapshot_ids:
            logger.error("回滚失败: 无可用检查点")
            return None, "无可用检查点"

        target_id = snapshot_ids[-1]
        snapshot = self._snapshots.get(target_id)
        loaded = self.load(target_id)

        if loaded is None and snapshot and snapshot.weights:
            loaded = snapshot.weights

        if loaded is None:
            if len(snapshot_ids) >= 2:
                target_id = snapshot_ids[-2]
                loaded = self.load(target_id)

        if loaded is None:
            logger.error("回滚失败: 无法加载任何检查点")
            return None, "加载失败"

        logger.warning("权重已回滚到: %s (%d次回滚)", target_id, self._rollback_count)
        return loaded, target_id

    def list_snapshots(self) -> List[dict]:
        """列出所有快照 (轻量, 不加载权重)"""
        result = []
        for sid, snap in self._snapshots.items():
            snap_dir = self._dir / sid
            mp = snap_dir / "manifest.json"
            if mp.exists():
                with open(mp) as f:
                    meta = json.load(f)
                result.append({
                    "snapshot_id": sid,
                    "step": meta.get("step", 0),
                    "files": meta.get("file_count", 0),
                    "timestamp": meta.get("timestamp_iso", ""),
                })
        return sorted(result, key=lambda x: x["timestamp"], reverse=True)

    def get_latest_snapshot_id(self) -> Optional[str]:
        all_ids = list(self._snapshots.keys())
        return all_ids[-1] if all_ids else None

    def get_stats(self) -> dict:
        return {
            "snapshots": len(self._snapshots),
            "max_snapshots": self._max_snapshots,
            "save_count": self._save_count,
            "rollback_count": self._rollback_count,
            "latest_snapshot": self.get_latest_snapshot_id(),
            "snapshot_dir": str(self._dir),
        }

    def cleanup(self):
        """清理所有检查点"""
        self._snapshots.clear()
        if self._dir.exists():
            shutil.rmtree(str(self._dir))
            self._dir.mkdir(parents=True, exist_ok=True)

    def _load_existing(self):
        """启动时加载已有检查点元数据"""
        if not self._dir.exists():
            return
        for snap_dir in sorted(self._dir.iterdir()):
            if not snap_dir.is_dir():
                continue
            mp = snap_dir / "manifest.json"
            if mp.exists():
                self._snapshots[snap_dir.name] = CheckpointSnapshot(
                    snapshot_id=snap_dir.name,
                    weights={},
                    timestamp=snap_dir.stat().st_mtime,
                )

