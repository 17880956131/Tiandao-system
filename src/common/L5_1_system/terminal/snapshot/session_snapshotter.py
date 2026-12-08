# -*- coding: utf-8 -*-
"""SessionSnapshotter — 会话状态快照器

参考设计：Scritty 标签页状态恢复
- 断点恢复
- 增量备份（diff-based）
- SQLite 后端持久化
- 压缩存储
- 会话级状态管理

架构：
  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
  │ save_check  │────▶│ diff计算    │────▶│ JSON/SQLite │
  │ (全量/增量)  │     │ (键级对比)   │     │  持久化     │
  └─────────────┘     └─────────────┘     └─────────────┘
         │
         ▼
  ┌─────────────┐     ┌─────────────┐
  │ restore     │◀────│ 元数据索引   │
  │ (合并回放)   │     │ (SQLite)    │
  └─────────────┘     └─────────────┘
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import copy
import hashlib
import json
import os
import sqlite3
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule

# 项目根目录（src/common/L5_1_system/terminal/snapshot/ → 上溯 5 层到仓库根）
_PROJECT_ROOT = Path(__file__).resolve().parents[5]


import logging
_logger = logging.getLogger(__name__)
class SessionSnapshotter(BaseModule):
    """会话状态快照器

    功能：
    - 定期保存系统状态快照（全量/增量）
    - 支持断点恢复（合并回放增量链）
    - SQLite 元数据索引 + JSON/ZLIB 数据持久化
    - 自动清理过期快照
    - 统计与监控

    参考：
    - Scritty: 标签页状态恢复
    """

    def __init__(
        self,
        checkpoint_interval: int = 300,
        max_checkpoints: int = 10,
        storage_backend: str = "sqlite",
        compression: bool = True,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.checkpoint_interval = checkpoint_interval
        self.max_checkpoints = max_checkpoints
        self.storage_backend = storage_backend
        self.compression = compression

        self._last_checkpoint: float = 0.0
        self._checkpoint_dir: Optional[Path] = None
        self._db_conn: Optional[sqlite3.Connection] = None
        self._initialized = False

        # 上一个完整快照（用于增量计算）
        self._last_full_state: Optional[Dict[str, Any]] = None
        self._last_full_id: Optional[str] = None

        # 统计
        self._stats = {
            "total_checkpoints": 0,
            "total_restores": 0,
            "incremental_count": 0,
            "full_count": 0,
            "bytes_saved": 0,
            "bytes_compressed": 0,
        }

    def initialize(self, checkpoint_dir: str = path_canon.canonicalize("data/checkpoints/")) -> None:
        """初始化快照存储"""
        # 相对路径一律解析到项目根目录，避免因 CWD 落在 src/ 而污染源码仓
        resolved = Path(checkpoint_dir) if os.path.isabs(checkpoint_dir) \
            else _PROJECT_ROOT / checkpoint_dir
        self._checkpoint_dir = resolved
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if self.storage_backend == "sqlite":
            db_path = self._checkpoint_dir / "snapshots.db"
            self._db_conn = sqlite3.connect(str(db_path))
            self._db_conn.execute("PRAGMA journal_mode=WAL")
            self._db_conn.execute("""
                CREATE TABLE IF NOT EXISTS snapshots (
                    id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    timestamp REAL,
                    checkpoint_type TEXT,
                    size_bytes INTEGER,
                    state_hash TEXT,
                    data BLOB
                )
            """)
            self._db_conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp
                ON snapshots(timestamp)
            """)
            self._db_conn.commit()

        self._initialized = True

    def save_checkpoint(
        self,
        state: Dict[str, Any],
        name: Optional[str] = None,
        force_full: bool = False,
    ) -> str:
        """保存状态快照

        Args:
            state: 要保存的状态字典
            name: 快照名称（可选）
            force_full: 强制全量保存（忽略增量）

        Returns:
            快照ID
        """
        if not self._initialized:
            self.initialize()

        checkpoint_id = name or f"checkpoint_{int(time.time() * 1000)}"
        timestamp = time.time()

        # 决定是否增量
        is_incremental = False
        if not force_full and self._last_full_state is not None:
            diff = self._compute_diff(self._last_full_state, state)
            if diff and len(diff) < len(state) * 0.5:
                is_incremental = True
                data = diff
                parent_id = self._last_full_id
            else:
                data = state
                parent_id = None
                self._last_full_state = copy.deepcopy(state)
                self._last_full_id = checkpoint_id
        else:
            data = state
            parent_id = None
            self._last_full_state = copy.deepcopy(state)
            self._last_full_id = checkpoint_id

        # 序列化
        json_bytes = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        raw_size = len(json_bytes)

        # 压缩
        if self.compression:
            stored_data = zlib.compress(json_bytes, level=6)
            compressed_size = len(stored_data)
        else:
            stored_data = json_bytes
            compressed_size = raw_size

        state_hash = hashlib.sha256(json_bytes).hexdigest()[:16]

        # 持久化
        if self.storage_backend == "sqlite" and self._db_conn is not None:
            self._db_conn.execute(
                """
                INSERT OR REPLACE INTO snapshots
                (id, parent_id, timestamp, checkpoint_type, size_bytes, state_hash, data)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    parent_id,
                    timestamp,
                    "incremental" if is_incremental else "full",
                    raw_size,
                    state_hash,
                    stored_data,
                ),
            )
            self._db_conn.commit()
        else:
            file_path = self._checkpoint_dir / f"{checkpoint_id}.json"
            if self.compression:
                file_path = file_path.with_suffix(".json.zlib")
                with open(file_path, "wb") as f:
                    f.write(stored_data)
            else:
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False, default=str)

        self._last_checkpoint = timestamp
        self._stats["total_checkpoints"] += 1
        if is_incremental:
            self._stats["incremental_count"] += 1
        else:
            self._stats["full_count"] += 1
        self._stats["bytes_saved"] += raw_size
        self._stats["bytes_compressed"] += compressed_size

        self._cleanup_old_checkpoints()
        return checkpoint_id

    def restore_checkpoint(
        self, checkpoint_id: str
    ) -> Optional[Dict[str, Any]]:
        """恢复状态快照

        如果是增量快照，自动回溯到最近的全量快照并合并。

        Args:
            checkpoint_id: 快照ID

        Returns:
            恢复的完整状态，失败返回 None
        """
        if not self._initialized:
            self.initialize()

        try:
            if self.storage_backend == "sqlite" and self._db_conn is not None:
                return self._restore_from_sqlite(checkpoint_id)
            else:
                return self._restore_from_files(checkpoint_id)
        except Exception:
            return None

    def _restore_from_sqlite(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        """从 SQLite 恢复"""
        cursor = self._db_conn.execute(
            "SELECT parent_id, checkpoint_type, data FROM snapshots WHERE id = ?",
            (checkpoint_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None

        parent_id, checkpoint_type, data_blob = row

        # 解压
        if self.compression:
            json_bytes = zlib.decompress(data_blob)
        else:
            json_bytes = data_blob
        state = json.loads(json_bytes.decode("utf-8"))

        # 增量：回溯到全量
        if checkpoint_type == "incremental" and parent_id:
            base_state = self._restore_from_sqlite(parent_id)
            if base_state is not None:
                merged = self._merge_diff(base_state, state)
                state = merged

        self._stats["total_restores"] += 1
        return state

    def _restore_from_files(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        """从文件恢复"""
        file_path = self._checkpoint_dir / f"{checkpoint_id}.json"
        compressed_path = file_path.with_suffix(".json.zlib")

        if compressed_path.exists():
            with open(compressed_path, "rb") as f:
                data = zlib.decompress(f.read())
            state = json.loads(data.decode("utf-8"))
        elif file_path.exists():
            with open(file_path, encoding="utf-8") as f:
                state = json.load(f)
        else:
            return None

        self._stats["total_restores"] += 1
        return state

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """列出所有可用快照"""
        if not self._initialized:
            self.initialize()

        if self.storage_backend == "sqlite" and self._db_conn is not None:
            cursor = self._db_conn.execute(
                """
                SELECT id, parent_id, timestamp, checkpoint_type, size_bytes, state_hash
                FROM snapshots
                ORDER BY timestamp DESC
                """
            )
            return [
                {
                    "id": row[0],
                    "parent_id": row[1],
                    "timestamp": row[2],
                    "type": row[3],
                    "size_bytes": row[4],
                    "hash": row[5],
                }
                for row in cursor.fetchall()
            ]
        else:
            checkpoints = []
            for f in sorted(
                self._checkpoint_dir.glob("checkpoint_*.json*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ):
                checkpoints.append(
                    {
                        "id": f.stem.split(".")[0],
                        "timestamp": f.stat().st_mtime,
                        "size_bytes": f.stat().st_size,
                        "type": "file",
                    }
                )
            return checkpoints

    def delete_checkpoint(self, checkpoint_id: str) -> bool:
        """删除指定快照"""
        try:
            if self.storage_backend == "sqlite" and self._db_conn is not None:
                self._db_conn.execute(
                    "DELETE FROM snapshots WHERE id = ?", (checkpoint_id,)
                )
                self._db_conn.commit()
            else:
                file_path = self._checkpoint_dir / f"{checkpoint_id}.json"
                compressed_path = file_path.with_suffix(".json.zlib")
                if compressed_path.exists():
                    compressed_path.unlink()
                elif file_path.exists():
                    file_path.unlink()
            return True
        except Exception:
            return False

    def _compute_diff(
        self, old: Dict[str, Any], new: Dict[str, Any]
    ) -> Dict[str, Any]:
        """计算两个字典的差异（只包含变化的键）"""
        diff = {}
        for key, new_val in new.items():
            old_val = old.get(key)
            if old_val != new_val:
                diff[key] = new_val
        # 标记为增量
        diff["__diff__"] = True
        return diff

    def _merge_diff(
        self, base: Dict[str, Any], diff: Dict[str, Any]
    ) -> Dict[str, Any]:
        """将增量合并到基础状态"""
        merged = copy.deepcopy(base)
        for key, val in diff.items():
            if key == "__diff__":
                continue
            merged[key] = val
        return merged

    def _cleanup_old_checkpoints(self) -> None:
        """清理过期快照（保留最新的 max_checkpoints 个）"""
        if self.storage_backend == "sqlite" and self._db_conn is not None:
            self._db_conn.execute(
                """
                DELETE FROM snapshots
                WHERE id NOT IN (
                    SELECT id FROM snapshots
                    ORDER BY timestamp DESC
                    LIMIT ?
                )
                """,
                (self.max_checkpoints,),
            )
            self._db_conn.commit()
        else:
            checkpoints = sorted(
                self._checkpoint_dir.glob("checkpoint_*.json*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in checkpoints[self.max_checkpoints :]:
                try:
                    old.unlink()
                except Exception as e:
                    _logger.warning("_cleanup_old_checkpoints 操作失败: %s", e)

    def should_checkpoint(self) -> bool:
        """检查是否应该创建新快照"""
        return time.time() - self._last_checkpoint >= self.checkpoint_interval

    def get_stats(self) -> Dict[str, Any]:
        """获取快照统计"""
        compression_ratio = 0.0
        if self._stats["bytes_saved"] > 0:
            compression_ratio = (
                self._stats["bytes_saved"] - self._stats["bytes_compressed"]
            ) / self._stats["bytes_saved"]

        return {
            **self._stats,
            "compression_ratio": round(compression_ratio, 4),
            "checkpoint_dir": str(self._checkpoint_dir) if self._checkpoint_dir else None,
            "storage_backend": self.storage_backend,
            "compression_enabled": self.compression,
        }

    def close(self) -> None:
        """关闭资源"""
        if self._db_conn is not None:
            self._db_conn.close()
            self._db_conn = None
        self._initialized = False

    def forward(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """前向传播：自动检查是否需要快照"""
        if self.should_checkpoint():
            self.save_checkpoint(state)
        return state

