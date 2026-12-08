# -*- coding: utf-8 -*-
"""
分片权重存储 — ⚠️ 已废弃，请使用 WeightSharder

v2.6.0 变更：两套分片系统合并（规则 J：基类共享与概念合并）
  - ShardedWeightStore (numpy .npy 格式, 无 hash 校验) → 废弃
  - WeightSharder (自定义 .nshard 格式, 有 hash 校验 + 按需加载) → 保留

本文件保留为向后兼容 shim，所有调用转发到 WeightSharder。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("ShardedWeight")
logger.warning("ShardedWeightStore 已废弃，请使用 WeightSharder")


class ShardedWeightStore(ToolBase):
    """已废弃 — 向后兼容 shim，转发到 WeightSharder"""

    def __init__(self, base_dir: str = path_canon.canonicalize("data/weights"),
                 max_shard_mb: int = 500):
        try:
            from common.L4_0_engines.infra.refine.shard import WeightSharder
        except ImportError:
            WeightSharder = None  # type: ignore
            logger.warning("L4 WeightSharder 不可用，ShardedWeightStore 降级为空实现")
        self.base_dir = Path(base_dir)
        self.max_shard_mb = max_shard_mb
        if WeightSharder is not None:
            self._sharder = WeightSharder(
                shard_dir=str(self.base_dir / "shards"),
                max_chunk_mb=max_shard_mb,
            )
        else:
            self._sharder = None

    def save(self, filename: str, array: np.ndarray,
             max_shard_mb: Optional[int] = None) -> str:
        """转发到 WeightSharder.shard"""
        if self._sharder is None:
            raise RuntimeError("L4 WeightSharder 不可用")
        name = filename.replace(".npy", "").replace(".npz", "")
        self._sharder.shard(name, {filename: array})
        return str(self.base_dir / "shards" / name)

    def save_dir(self, directory: str, max_shard_mb: Optional[int] = None):
        """转发到 WeightSharder.save_dir"""
        if self._sharder is None:
            raise RuntimeError("L4 WeightSharder 不可用")
        self._sharder.save_dir(directory, max_shard_mb)

    def load(self, filename: str) -> Optional[np.ndarray]:
        """转发到 WeightSharder.load_module (单数组兼容)"""
        if self._sharder is None:
            return None
        name = filename.replace(".npy", "").replace(".npz", "")
        result = self._sharder.load_module(name)
        if result:
            return list(result.values())[0]
        path = self.base_dir / filename
        if path.exists():
            return np.load(str(path))
        return None

    def info(self, filename: str) -> Dict[str, Any]:
        """转发到 WeightSharder.get_index"""
        if self._sharder is None:
            return {"path": str(self.base_dir / filename), "sharded": False,
                    "error": "WeightSharder unavailable"}
        name = filename.replace(".npy", "").replace(".npz", "")
        idx = self._sharder.get_index(name)
        if idx:
            return {
                "path": str(self.base_dir / "shards" / name),
                "sharded": True,
                "size_mb": idx.total_size_mb,
                "num_shards": idx.total_chunks,
                "shape": idx.chunks[0].shape if idx.chunks else [],
                "dtype": idx.chunks[0].dtype if idx.chunks else "",
            }
        return {"path": str(self.base_dir / filename), "sharded": False,
                "error": "not found"}

    def list_weights(self) -> List[Dict[str, Any]]:
        """转发到 WeightSharder.list_modules"""
        if self._sharder is None:
            return []
        return [self.info(m) for m in self._sharder.list_modules()]

    def migrate_to_sharded(self, filename: str) -> bool:
        """转发到 WeightSharder (自动分片)"""
        if self._sharder is None:
            return False
        path = self.base_dir / filename
        if not path.exists():
            return False
        arr = np.load(str(path))
        if arr.nbytes <= self.max_shard_mb * 1024 * 1024:
            return False
        self.save(filename, arr)
        return True


def demo_sharded_store():
    """废弃 demo — 转发到 WeightSharder"""
    try:
        from common.L4_0_engines.infra.refine.shard import WeightSharder
    except ImportError:
        print("L4 WeightSharder 不可用，无法运行 demo")
        return
    print("ShardedWeightStore 已废弃，使用 WeightSharder:")
    sharder = WeightSharder("data/weights/shards", max_chunk_mb=500)
    print(f"  分片目录: {sharder._dir}")
    print(f"  已注册模块: {sharder.list_modules()}")


__all__ = ["ShardedWeightStore", "demo_sharded_store"]

