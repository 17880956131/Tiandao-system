# -*- coding: utf-8 -*-
"""
推理缓存 — Bypass 冗余前向计算
=================================

问题:
  同一份 sensory_input(256D) 被以下 N 条路径独立消费：
    A) LearnTrainer.train_step() (NumPy 自编码)
    B) HilbertRealtimeBridge.feed() (量子编码+演化)
    C) CognitiveConsciousnessMatrix.update() (FFT+能量)
    D) UnifiedTrainingSystem.unified_train_step() (PyTorch 前向)
    E) DualLine training (双线验证)
   → 每个路径独立计算特征编码，大量重复前向

方案:
  LRU 缓存: (sensory_hash, consumer_name) → 编码结果
  基于哈希的快速命中 → 跳过重复计算
  增量更新检测 → 仅当 sensory 变化 > 阈值才重新计算

用法:
  cache = InferenceCache(max_entries=256)

  result = cache.get_or_compute(
      sensory_hash, "hrt_bridge",
      compute_fn=lambda: hrt_bridge.feed(sensory)
  )
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import hashlib
import logging
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class InferenceCache(ToolBase):
    """推理结果 LRU 缓存

    缓存键: (sensory_hash, consumer_label)
    缓存值: (timestamp, result_dict_or_array)

    自动检测 sensory 变化，仅变化时重新计算。
    """
    hit_count: 'Any' = None
    input_hash: 'Any' = None
    last_access: 'Any' = None
    output_vector: 'Any' = None

    def __init__(self, max_entries: int = 256):
        self._max_entries = max_entries
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._timestamps: OrderedDict[str, float] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def hash_sensory(self, sensory: np.ndarray) -> str:
        """快速 sensory 哈希"""
        try:
            arr = np.asarray(sensory, dtype=np.float32).ravel()
            # 取首尾和中间段
            n = len(arr)
            seg = np.concatenate([
                arr[:min(16, n)],
                arr[max(0, n//2-8):min(n, n//2+8)],
                arr[max(0, n-16):],
            ])
            return hashlib.sha256(seg.tobytes()).hexdigest()[:16]
        except Exception:
            return str(time.time_ns())

    def get_or_compute(self, sensory_hash: str, label: str,
                       compute_fn: Callable[[], Any],
                       max_age: float = 2.0) -> Any:
        """获取缓存或执行计算

        Args:
            sensory_hash: sensory 数据的哈希值
            label: 消费者标识 (e.g. "hrt_bridge", "trainer_step")
            compute_fn: 当缓存未命中时执行的计算函数
            max_age: 缓存最大有效期 (秒)

        Returns:
            缓存或计算结果
        """
        key = f"{sensory_hash}:{label}"

        if key in self._store:
            age = time.time() - self._timestamps.get(key, 0)
            if age <= max_age:
                self._hits += 1
                self._store.move_to_end(key)
                return self._store[key]

            # 过期 → 删除
            del self._store[key]
            del self._timestamps[key]

        # 未命中 → 计算
        self._misses += 1
        try:
            result = compute_fn()
        except Exception as e:
            logger.debug("InferenceCache compute failed for %s: %s", label, e)
            return None

        # 存入缓存
        self._store[key] = result
        self._timestamps[key] = time.time()

        # LRU 驱逐
        while len(self._store) > self._max_entries:
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]
            del self._timestamps[oldest_key]
            self._evictions += 1

        return result

    def preload(self, sensory_hash: str, label: str, value: Any):
        """预加载缓存 (例如 batch 编码后写入)"""
        key = f"{sensory_hash}:{label}"
        self._store[key] = value
        self._timestamps[key] = time.time()

    def invalidate(self, label: Optional[str] = None):
        """清除特定消费者或所有缓存"""
        if label is None:
            self._store.clear()
            self._timestamps.clear()
            return

        to_delete = [k for k in self._store if k.endswith(f":{label}")]
        for k in to_delete:
            del self._store[k]
            self._timestamps.pop(k, None)

    def clear_expired(self, max_age: float = 10.0):
        """清除所有过期条目"""
        now = time.time()
        to_delete = [
            k for k, ts in self._timestamps.items()
            if now - ts > max_age
        ]
        for k in to_delete:
            del self._store[k]
            del self._timestamps[k]

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / max(total, 1)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "size": len(self._store),
            "max_entries": self._max_entries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self.hit_rate, 4),
            "evictions": self._evictions,
        }


__all__ = ["InferenceCache"]
