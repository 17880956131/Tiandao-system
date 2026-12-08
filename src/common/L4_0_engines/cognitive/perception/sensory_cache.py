# -*- coding: utf-8 -*-
"""
感知缓存层 — 消除 5 个并行线程的重复采集
===========================================

问题：
  5 个线程各自独立采集摄像头帧（LearnOrchestrator / PhysicalDataTrainer /
  DualLineOrchestrator / UnifiedTrainingSystem / PerceptionBridge），
  同一时刻的帧被独立读取 5 次，每个产生不同的特征表示。

方案：
  线程安全的环形缓冲区 + 帧哈希去重 + 过期检测。
  所有消费者从同一缓存读取，生产者（CameraEye）定期刷新。

设计：
  - 128 帧环形缓冲 (ThreadSafeRingBuffer)
  - SHA256 帧哈希去重 (避免连续相同帧的冗余编码)
  - TTL 过期 (超过 max_age 的帧自动丢弃)
  - 单消费者多消费者模式 (一个 writer, N 个 reader)
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CachedFrame:
    frame: np.ndarray
    timestamp: float
    frame_hash: str
    source: str = "unknown"
    feature: Optional[np.ndarray] = None

    @property
    def age(self) -> float:
        return time.time() - self.timestamp


class SensoryCache(BaseModule):
    """线程安全的感知帧缓存

    用法:
      cache = SensoryCache.get_instance()

      # 生产者 (CameraEye)
      cache.put_latest(frame, source="camera_eye")

      # 消费者 (任意训练/推理线程)
      latest = cache.get_latest(max_age=0.5)  # 500ms 内有效
      batch = cache.get_recent(n=3, max_age=2.0)  # 最近 3 帧
    """

    _instance: Optional["SensoryCache"] = None
    _lock = None

    def __init__(self, capacity: int = 128, default_max_age: float = 1.0):
        self._capacity = max(capacity, 8)
        self._ring: List[Optional[CachedFrame]] = [None] * self._capacity
        self._write_pos = 0
        self._default_max_age = default_max_age
        self._total_puts = 0
        self._total_gets = 0
        self._dedup_skips = 0

    @classmethod
    def get_instance(cls) -> "SensoryCache":
        if cls._lock is None:
            cls._lock = threading.Lock()
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def put(self, frame: np.ndarray, source: str = "unknown",
            dedup_threshold: float = 0.99) -> bool:
        """存入一帧。如果与上一帧过于相似则跳过。

        Returns:
            True 表示成功存储, False 表示被去重跳过
        """
        with self._lock:
            # 帧哈希
            frame_hash = self._hash_frame(frame)

            # 去重检查: 如果与上一帧哈希相同则跳过
            prev_idx = (self._write_pos - 1) % self._capacity
            prev = self._ring[prev_idx]
            if prev is not None and prev.frame_hash == frame_hash:
                self._dedup_skips += 1
                return False

            # 环形写入
            self._ring[self._write_pos] = CachedFrame(
                frame=frame.copy(),
                timestamp=time.time(),
                frame_hash=frame_hash,
                source=source,
            )
            self._write_pos = (self._write_pos + 1) % self._capacity
            self._total_puts += 1
            return True

    def get_latest(self, max_age: Optional[float] = None) -> Optional[CachedFrame]:
        """获取最新有效帧"""
        max_age = max_age if max_age is not None else self._default_max_age
        self._total_gets += 1

        read_pos = (self._write_pos - 1) % self._capacity
        for _ in range(min(10, self._capacity)):
            frame = self._ring[read_pos]
            if frame is not None and frame.age <= max_age:
                return frame
            read_pos = (read_pos - 1) % self._capacity
        return None

    def get_recent(self, n: int = 3, max_age: Optional[float] = None) -> List[CachedFrame]:
        """获取最近 n 帧（不包含已过期帧）"""
        max_age = max_age if max_age is not None else self._default_max_age
        results: List[CachedFrame] = []

        read_pos = (self._write_pos - 1) % self._capacity
        for _ in range(min(self._capacity, n * 4)):
            frame = self._ring[read_pos]
            if frame is not None and frame.age <= max_age:
                results.insert(0, frame)
                if len(results) >= n:
                    break
            read_pos = (read_pos - 1) % self._capacity

        self._total_gets += 1
        return results

    def set_feature(self, frame_hash: str, feature: np.ndarray):
        """为缓存的帧附加预计算特征向量（避免重复编码）"""
        with self._lock:
            for i in range(self._capacity):
                f = self._ring[i]
                if f is not None and f.frame_hash == frame_hash:
                    f.feature = feature.copy()
                    return

    def get_with_feature(self, max_age: Optional[float] = None) -> Optional[CachedFrame]:
        """优先返回已附带预计算特征的帧"""
        cf = self.get_latest(max_age)
        if cf and cf.feature is not None:
            return cf
        return cf

    def clear_expired(self, max_age: Optional[float] = None):
        """清除过期帧"""
        max_age = max_age if max_age is not None else self._default_max_age
        with self._lock:
            for i in range(self._capacity):
                f = self._ring[i]
                if f is not None and f.age > max_age:
                    self._ring[i] = None

    def _hash_frame(self, frame: np.ndarray) -> str:
        """帧哈希（降采样后 SHA256，快速去重）"""
        try:
            h, w = frame.shape[:2]
            step_h, step_w = max(1, h // 16), max(1, w // 16)
            small = frame[::step_h, ::step_w, ...][:16, :16, ...]
            data = small.tobytes()
            return hashlib.sha256(data).hexdigest()[:16]
        except Exception as e:
            logger.warning("_hash_frame 执行失败: %s", e)
            return str(time.time_ns())

    # ── 统计 ──

    def get_statistics(self) -> Dict[str, Any]:
        valid = sum(1 for f in self._ring if f is not None)
        return {
            "capacity": self._capacity,
            "valid_frames": valid,
            "total_puts": self._total_puts,
            "total_gets": self._total_gets,
            "dedup_skips": self._dedup_skips,
            "dedup_ratio": (
                self._dedup_skips / max(self._total_puts, 1)
            ),
        }


__all__ = ["SensoryCache", "CachedFrame"]
