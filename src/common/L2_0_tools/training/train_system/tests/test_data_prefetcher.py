# -*- coding: utf-8 -*-
"""
数据预加载与缓存测试
"""
import pytest
import time
import torch
from torch.utils.data import Dataset, TensorDataset

try:
    from common.L2_0_tools.training.train_system.data_prefetcher import (
        AsyncDataPrefetcher,
        DataCache,
        CachedDataset,
        PrefetchDataLoader,
    )
except ImportError:
    pytest.skip("数据预加载模块未安装", allow_module_level=True)


class SlowDataset(Dataset):
    """模拟慢速数据加载"""

    def __init__(self, size=100, delay_ms=5):
        self.size = size
        self.delay_ms = delay_ms
        self.data = torch.randn(size, 10)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        time.sleep(self.delay_ms / 1000.0)
        return self.data[idx]


class TestDataCache:
    """数据缓存测试"""

    def test_cache_basic(self):
        cache = DataCache(max_size=3)

        cache.put("a", torch.tensor([1.0]))
        cache.put("b", torch.tensor([2.0]))

        assert cache.get("a") is not None
        assert cache.get("b") is not None
        assert cache.get("c") is None

    def test_cache_lru_eviction(self):
        cache = DataCache(max_size=2)

        cache.put("a", "value_a")
        cache.put("b", "value_b")
        cache.get("a")
        cache.put("c", "value_c")

        assert cache.get("a") is not None
        assert cache.get("b") is None
        assert cache.get("c") is not None

    def test_cache_stats(self):
        cache = DataCache(max_size=10)

        for i in range(5):
            cache.put(f"key_{i}", f"value_{i}")

        for i in range(5):
            cache.get(f"key_{i}")

        stats = cache.get_stats()
        assert stats["hits"] == 5
        assert stats["misses"] == 0
        assert stats["hit_rate"] == 1.0

    def test_cache_memory_limit(self):
        cache = DataCache(max_size=100, max_memory_mb=0.001)

        for i in range(20):
            cache.put(f"key_{i}", torch.randn(100, 100))

        stats = cache.get_stats()
        assert stats["evictions"] > 0


class TestCachedDataset:
    """缓存数据集测试"""

    def test_cached_dataset(self):
        base = TensorDataset(torch.randn(10, 5))
        cached = CachedDataset(base, cache=DataCache(max_size=5))

        _ = cached[0]
        _ = cached[0]

        stats = cached.get_cache_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1


class TestAsyncDataPrefetcher:
    """异步预加载测试"""

    def test_prefetcher_basic(self):
        dataset = SlowDataset(size=20, delay_ms=2)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4)

        prefetcher = AsyncDataPrefetcher(loader, num_prefetch=2)

        count = 0
        for batch in prefetcher:
            assert batch.shape[0] == 4
            count += 1

        assert count == 5
        prefetcher.stop()

    def test_prefetcher_stats(self):
        dataset = SlowDataset(size=12, delay_ms=1)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4)

        prefetcher = AsyncDataPrefetcher(loader, num_prefetch=2)

        for _ in prefetcher:
            pass

        stats = prefetcher.get_stats()
        assert stats["total_batches"] >= 3
        assert stats["prefetched"] >= 2
        prefetcher.stop()


class TestPrefetchDataLoader:
    """多级预取 DataLoader 测试"""

    def test_prefetch_dataloader(self):
        dataset = TensorDataset(torch.randn(20, 10))
        loader = PrefetchDataLoader(
            dataset,
            batch_size=4,
            num_prefetch=2,
            cache_size=10,
        )

        count = 0
        for batch in loader:
            assert batch[0].shape == (4, 10)
            count += 1

        assert count == 5

        stats = loader.get_stats()
        assert stats["batch_size"] == 4
        assert stats["num_prefetch"] == 2

    def test_prefetch_dataloader_without_prefetch(self):
        dataset = TensorDataset(torch.randn(8, 5))
        loader = PrefetchDataLoader(
            dataset,
            batch_size=2,
            num_prefetch=0,
        )

        count = 0
        for batch in loader:
            count += 1

        assert count == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
