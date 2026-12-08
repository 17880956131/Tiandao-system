# -*- coding: utf-8 -*-
"""
异步数据预加载与缓存模块 — 减少训练等待时间

功能:
  1. AsyncDataPrefetcher: 后台线程预取下一批次数据
  2. DataCache: LRU 缓存高频样本，避免重复磁盘读取
  3. PrefetchDataLoader: 包装 DataLoader，支持多级预取

预期效果: 数据等待时间 < 总训练时间 5%
"""
import threading
import queue
import time
import logging
from typing import Any, Dict, Iterator, List, Optional, Callable
from collections import OrderedDict

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None
    DataLoader = object
    Dataset = object

_logger = logging.getLogger(__name__)


class AsyncDataPrefetcher:
    """
    异步数据预加载器。

    使用后台线程提前加载下一批数据，与模型计算并行。

    Args:
        data_loader: PyTorch DataLoader
        num_prefetch: 预取批次数量（默认 2）
        device: 目标设备（用于提前转移张量）
    """

    def __init__(self, data_loader: DataLoader, num_prefetch: int = 2, device=None):
        if not _HAS_TORCH:
            raise ImportError("PyTorch 未安装")

        self.data_loader = data_loader
        self.num_prefetch = max(1, num_prefetch)
        self.device = device

        self._queue: queue.Queue = queue.Queue(maxsize=num_prefetch)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._iterator: Optional[Iterator] = None

        # 统计
        self._stats = {
            "prefetched": 0,
            "wait_time_ms": 0.0,
            "total_batches": 0,
        }

    def __iter__(self):
        self._start()
        return self

    def __next__(self):
        start = time.perf_counter()

        if self._thread is None or not self._thread.is_alive():
            raise StopIteration

        try:
            batch = self._queue.get(timeout=30.0)
        except queue.Empty:
            raise StopIteration

        wait_ms = (time.perf_counter() - start) * 1000
        self._stats["wait_time_ms"] += wait_ms
        self._stats["total_batches"] += 1

        if batch is None:
            raise StopIteration

        return batch

    def _start(self):
        """启动预取线程"""
        self._stop_event.clear()
        self._iterator = iter(self.data_loader)
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def _prefetch_loop(self):
        """后台预取循环"""
        try:
            for batch in self._iterator:
                if self._stop_event.is_set():
                    break

                if self.device is not None:
                    batch = self._move_to_device(batch, self.device)

                try:
                    self._queue.put(batch, timeout=5.0)
                    self._stats["prefetched"] += 1
                except queue.Full:
                    break
        except Exception as e:
            _logger.warning("[预加载] 后台线程异常: %s", e)
        finally:
            try:
                self._queue.put(None, timeout=1.0)
            except queue.Full as e:
                _logger.warning("_prefetch_loop 操作失败: %s", e)

    def _move_to_device(self, batch, device):
        """将批次数据转移到目标设备"""
        if isinstance(batch, torch.Tensor):
            return batch.to(device, non_blocking=True)
        elif isinstance(batch, (list, tuple)):
            return type(batch)(self._move_to_device(b, device) for b in batch)
        elif isinstance(batch, dict):
            return {k: self._move_to_device(v, device) for k, v in batch.items()}
        return batch

    def stop(self):
        """停止预取"""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        avg_wait = 0.0
        if self._stats["total_batches"] > 0:
            avg_wait = self._stats["wait_time_ms"] / self._stats["total_batches"]
        return {
            **self._stats,
            "avg_wait_ms": round(avg_wait, 2),
            "queue_size": self._queue.qsize(),
        }

    def __len__(self):
        return len(self.data_loader)

    def __del__(self):
        self.stop()


class DataCache:
    """
    训练数据 LRU 缓存。

    缓存高频访问的样本，减少磁盘 I/O。

    Args:
        max_size: 最大缓存条目数
        max_memory_mb: 最大缓存内存（MB）
    """

    def __init__(self, max_size: int = 1000, max_memory_mb: float = 100.0):
        self.max_size = max_size
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        self._cache: OrderedDict = OrderedDict()
        self._memory_usage = 0
        self._lock = threading.RLock()

        self._stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
        }

    def get(self, key: str) -> Optional[Any]:
        """获取缓存项"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._stats["hits"] += 1
                return self._cache[key]
            self._stats["misses"] += 1
            return None

    def put(self, key: str, value: Any) -> bool:
        """添加缓存项"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return True

            item_size = self._estimate_size(value)

            while (len(self._cache) >= self.max_size or
                   self._memory_usage + item_size > self.max_memory_bytes):
                if not self._cache:
                    break
                self._evict_lru()

            self._cache[key] = value
            self._memory_usage += item_size
            return True

    def _evict_lru(self):
        """淘汰最久未使用的项"""
        if self._cache:
            key, value = self._cache.popitem(last=False)
            self._memory_usage -= self._estimate_size(value)
            self._stats["evictions"] += 1

    def _estimate_size(self, value: Any) -> int:
        """估算对象内存大小（字节）"""
        if _HAS_TORCH and isinstance(value, torch.Tensor):
            return value.element_size() * value.nelement()
        elif isinstance(value, (list, tuple)):
            return sum(self._estimate_size(v) for v in value)
        elif isinstance(value, dict):
            return sum(self._estimate_size(v) for v in value.values())
        elif isinstance(value, str):
            return len(value.encode('utf-8'))
        return 64

    def clear(self):
        """清空缓存"""
        with self._lock:
            self._cache.clear()
            self._memory_usage = 0

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            hit_rate = self._stats["hits"] / max(total, 1)
            return {
                **self._stats,
                "size": len(self._cache),
                "memory_usage_mb": round(self._memory_usage / (1024 ** 2), 2),
                "hit_rate": round(hit_rate, 4),
                "max_size": self.max_size,
            }


class CachedDataset(Dataset):
    """
    带缓存的 Dataset 包装器。

    包装原始 Dataset，在内存中缓存常用样本。
    """

    def __init__(self, base_dataset: Dataset, cache: Optional[DataCache] = None,
                 cache_key_fn: Optional[Callable[[int], str]] = None):
        self.base_dataset = base_dataset
        self.cache = cache or DataCache()
        self.cache_key_fn = cache_key_fn or (lambda idx: f"sample_{idx}")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        key = self.cache_key_fn(idx)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        value = self.base_dataset[idx]
        self.cache.put(key, value)
        return value

    def get_cache_stats(self) -> Dict[str, Any]:
        return self.cache.get_stats()


class PrefetchDataLoader:
    """
    多级预取 DataLoader。

    组合缓存 + 异步预取，最大化数据吞吐量。

    Usage:
        loader = PrefetchDataLoader(dataset, batch_size=4, num_workers=2,
                                     num_prefetch=2, cache_size=500)
        for batch in loader:
            # batch 已预加载到设备
            ...
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = False,
        num_prefetch: int = 2,
        cache_size: int = 0,
        device=None,
        collate_fn=None,
        drop_last: bool = False,
    ):
        if not _HAS_TORCH:
            raise ImportError("PyTorch 未安装")

        # 可选: 包装缓存
        if cache_size > 0:
            dataset = CachedDataset(dataset, cache=DataCache(max_size=cache_size))

        self._data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )

        self.num_prefetch = num_prefetch
        self.device = device
        self._prefetcher: Optional[AsyncDataPrefetcher] = None

    def __iter__(self):
        if self.num_prefetch > 0:
            self._prefetcher = AsyncDataPrefetcher(
                self._data_loader, num_prefetch=self.num_prefetch, device=self.device
            )
            return iter(self._prefetcher)
        return iter(self._data_loader)

    def __len__(self):
        return len(self._data_loader)

    def get_stats(self) -> Dict[str, Any]:
        """获取数据加载统计"""
        stats = {
            "batch_size": self._data_loader.batch_size,
            "num_workers": self._data_loader.num_workers,
            "num_prefetch": self.num_prefetch,
        }
        if self._prefetcher is not None:
            stats["prefetch"] = self._prefetcher.get_stats()
        return stats
