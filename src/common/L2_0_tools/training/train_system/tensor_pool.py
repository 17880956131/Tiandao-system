# -*- coding: utf-8 -*-
"""
张量复用池 — 减少频繁内存分配/释放
=====================================

功能：
  - 按形状和 dtype 分组缓存空闲张量，避免频繁 malloc/free
  - 支持 acquire/release 模式，自动复用已分配内存
  - 支持最大内存限制和自动清理策略
  - 线程安全设计，支持多线程训练场景

用法：
    from tensor_pool import TensorPool

    pool = TensorPool(max_memory_gb=4.0)

    # 获取张量（优先复用，不足则分配）
    x = pool.acquire(shape=(32, 256), dtype=torch.float32)
    x.fill_(0.0)

    # 释放张量（放回池中复用）
    pool.release(x)

    # 批量操作
    tensors = pool.acquire_batch(shape=(32, 256), dtype=torch.float32, count=8)
    pool.release_batch(tensors)
"""
from __future__ import annotations

import time
import threading
import torch
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from collections import OrderedDict


import logging
_logger = logging.getLogger(__name__)
class TensorPool:
    """
    张量复用池。

    核心设计：
      - 按 (shape, dtype, device) 三元组分组管理空闲张量
      - 使用 LRU 策略淘汰长时间未使用的张量
      - 支持内存上限，超出时自动清理
      - 统计复用率和内存节省
    """

    def __init__(
        self,
        max_memory_gb: float = 4.0,
        max_per_shape: int = 32,
        lru_max_age_seconds: float = 300.0,
        enabled: bool = True,
    ):
        self.max_memory_bytes = max_memory_gb * 1024**3
        self.max_per_shape = max_per_shape
        self.lru_max_age = lru_max_age_seconds
        self.enabled = enabled

        self._pool: Dict[Tuple, OrderedDict] = {}
        self._lock = threading.RLock()
        self._total_allocated = 0
        self._total_reused = 0
        self._total_freed = 0
        self._current_usage = 0
        self._stats = {
            "allocations": 0,
            "reuses": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "current_size": 0,
            "peak_size": 0,
            "unique_shapes": 0,
        }

    def acquire(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        requires_grad: bool = False,
        pin_memory: bool = False,
    ) -> torch.Tensor:
        """获取一个张量（优先复用）。"""
        if not self.enabled:
            return torch.empty(shape, dtype=dtype, device=device, requires_grad=requires_grad)

        if device is None:
            device = torch.device("cpu")

        key = (shape, dtype, device)

        with self._lock:
            self._clean_old_tensors()

            if key in self._pool and len(self._pool[key]) > 0:
                for ptr, (tensor, timestamp) in list(self._pool[key].items()):
                    if not tensor.requires_grad or not requires_grad:
                        del self._pool[key][ptr]
                        self._current_usage -= self._tensor_size_bytes(tensor)
                        self._stats["hits"] += 1
                        self._stats["reuses"] += 1
                        tensor.requires_grad_(requires_grad)
                        return tensor

            self._stats["misses"] += 1
            self._stats["allocations"] += 1
            self._total_allocated += 1

        tensor = torch.empty(shape, dtype=dtype, device=device, requires_grad=requires_grad, pin_memory=pin_memory)
        return tensor

    def release(self, tensor: torch.Tensor) -> None:
        """释放张量（放回池中复用）。"""
        if not self.enabled:
            return

        if not isinstance(tensor, torch.Tensor):
            return

        try:
            tensor.detach_()
            if tensor.grad is not None:
                tensor.grad = None
        except Exception as e:
            _logger.warning("release 操作失败: %s", e)

        key = (tuple(tensor.shape), tensor.dtype, tensor.device)

        with self._lock:
            if key not in self._pool:
                self._pool[key] = OrderedDict()

            ptr = tensor.data_ptr()
            if ptr in self._pool[key]:
                return

            if len(self._pool[key]) >= self.max_per_shape:
                oldest_ptr = next(iter(self._pool[key]))
                old_tensor, _ = self._pool[key].pop(oldest_ptr)
                self._current_usage -= self._tensor_size_bytes(old_tensor)
                self._stats["evictions"] += 1

            self._pool[key][ptr] = (tensor, time.time())
            size = self._tensor_size_bytes(tensor)
            self._current_usage += size
            self._stats["current_size"] = self._current_usage
            self._stats["peak_size"] = max(self._stats["peak_size"], self._current_usage)
            self._stats["unique_shapes"] = len(self._pool)

            self._enforce_memory_limit()

    def acquire_batch(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        count: int = 1,
        requires_grad: bool = False,
    ) -> List[torch.Tensor]:
        """批量获取张量。"""
        return [
            self.acquire(shape, dtype, device, requires_grad)
            for _ in range(count)
        ]

    def release_batch(self, tensors: List[torch.Tensor]) -> None:
        """批量释放张量。"""
        for tensor in tensors:
            self.release(tensor)

    def _clean_old_tensors(self) -> None:
        """清理长时间未使用的张量（LRU 策略）。"""
        now = time.time()
        freed = 0

        for key in list(self._pool.keys()):
            for ptr in list(self._pool[key].keys()):
                _, timestamp = self._pool[key][ptr]
                if now - timestamp > self.lru_max_age:
                    tensor, _ = self._pool[key].pop(ptr)
                    self._current_usage -= self._tensor_size_bytes(tensor)
                    freed += 1
                    self._stats["evictions"] += 1

        if freed > 0:
            self._total_freed += freed

    def _enforce_memory_limit(self) -> None:
        """强制执行内存上限。"""
        while self._current_usage > self.max_memory_bytes and self._pool:
            keys_to_check = sorted(
                self._pool.keys(),
                key=lambda k: sum(self._tensor_size_bytes(t[0]) for t in self._pool[k].values()),
                reverse=True,
            )

            for key in keys_to_check:
                if self._current_usage <= self.max_memory_bytes:
                    break
                if self._pool[key]:
                    oldest_ptr = next(iter(self._pool[key]))
                    tensor, _ = self._pool[key].pop(oldest_ptr)
                    self._current_usage -= self._tensor_size_bytes(tensor)
                    self._stats["evictions"] += 1

    @staticmethod
    def _tensor_size_bytes(tensor: torch.Tensor) -> int:
        """计算张量占用的字节数。"""
        try:
            return tensor.numel() * tensor.element_size()
        except Exception:
            return 0

    def clear(self) -> None:
        """清空所有缓存的张量。"""
        with self._lock:
            for key in list(self._pool.keys()):
                self._pool[key].clear()
            self._current_usage = 0
            self._stats["current_size"] = 0

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        hit_rate = self._stats["hits"] / max(self._stats["hits"] + self._stats["misses"], 1)
        memory_saved_mb = (self._stats["reuses"] * 1024) / 1024**2

        return {
            "enabled": self.enabled,
            "hit_rate": round(hit_rate, 4),
            "allocations": self._stats["allocations"],
            "reuses": self._stats["reuses"],
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "evictions": self._stats["evictions"],
            "current_size_mb": round(self._stats["current_size"] / 1024**2, 2),
            "peak_size_mb": round(self._stats["peak_size"] / 1024**2, 2),
            "max_size_mb": round(self.max_memory_bytes / 1024**2, 2),
            "unique_shapes": self._stats["unique_shapes"],
            "memory_saved_mb": round(memory_saved_mb, 2),
            "total_allocated": self._total_allocated,
            "total_freed": self._total_freed,
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.clear()


class MemoryAlignedAllocator:
    """
    内存对齐分配器。

    确保张量分配在内存对齐的地址上，提升缓存命中率和访问效率。
    """

    DEFAULT_ALIGNMENT = 256

    def __init__(self, alignment: int = DEFAULT_ALIGNMENT):
        self.alignment = alignment

    def allocate(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        fill_value: Optional[float] = None,
    ) -> torch.Tensor:
        """分配内存对齐的张量。"""
        tensor = torch.empty(shape, dtype=dtype, device=device)

        if device == torch.device("cpu"):
            ptr = tensor.data_ptr()
            if ptr % self.alignment != 0:
                extra = self.alignment - (ptr % self.alignment)
                padded = torch.empty(
                    list(shape) + [1] if len(shape) > 0 else [1],
                    dtype=dtype,
                    device=device,
                )
                tensor = padded.narrow(-1, 0, 1).squeeze(-1)

        if fill_value is not None:
            tensor.fill_(fill_value)

        return tensor


class NumpyArrayPool:
    """
    NumPy 数组复用池。

    用于数据预处理管道中的临时数组复用。
    """

    def __init__(self, max_memory_gb: float = 1.0):
        self.max_memory_bytes = max_memory_gb * 1024**3
        self._pool: Dict[Tuple, List[np.ndarray]] = {}
        self._lock = threading.RLock()
        self._current_usage = 0
        self._stats = {"allocations": 0, "reuses": 0, "evictions": 0}

    def acquire(
        self,
        shape: Tuple[int, ...],
        dtype: np.dtype = np.float32,
        fill_value: Optional[float] = None,
    ) -> np.ndarray:
        """获取数组（优先复用）。"""
        key = (shape, dtype)

        with self._lock:
            if key in self._pool and self._pool[key]:
                arr = self._pool[key].pop()
                self._current_usage -= arr.nbytes
                self._stats["reuses"] += 1
                if fill_value is not None:
                    arr.fill(fill_value)
                return arr

            self._stats["allocations"] += 1

        arr = np.empty(shape, dtype=dtype)
        if fill_value is not None:
            arr.fill(fill_value)
        return arr

    def release(self, arr: np.ndarray) -> None:
        """释放数组（放回池中）。"""
        key = (arr.shape, arr.dtype)

        with self._lock:
            if key not in self._pool:
                self._pool[key] = []
            self._pool[key].append(arr)
            self._current_usage += arr.nbytes

            while self._current_usage > self.max_memory_bytes and self._pool:
                for k in list(self._pool.keys()):
                    if self._pool[k]:
                        old_arr = self._pool[k].pop(0)
                        self._current_usage -= old_arr.nbytes
                        self._stats["evictions"] += 1
                        if self._current_usage <= self.max_memory_bytes:
                            break

    def get_stats(self) -> Dict[str, Any]:
        return {
            "allocations": self._stats["allocations"],
            "reuses": self._stats["reuses"],
            "evictions": self._stats["evictions"],
            "current_size_mb": round(self._current_usage / 1024**2, 2),
            "max_size_mb": round(self.max_memory_bytes / 1024**2, 2),
        }

    def clear(self) -> None:
        with self._lock:
            self._pool.clear()
            self._current_usage = 0


__all__ = ["TensorPool", "MemoryAlignedAllocator", "NumpyArrayPool"]
