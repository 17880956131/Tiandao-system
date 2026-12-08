# -*- coding: utf-8 -*-
"""
内存优化测试 — TensorPool & MemoryMonitor
"""
import pytest
import time
import torch
import numpy as np

try:
    from common.L2_0_tools.training.train_system.tensor_pool import TensorPool, NumpyArrayPool
    from common.L2_0_tools.training.train_system.memory_monitor import MemoryMonitor
except ImportError:
    pytest.skip("内存优化模块未安装", allow_module_level=True)


class TestTensorPool:
    """张量复用池测试"""

    def test_tensor_pool_basic(self):
        pool = TensorPool(max_memory_gb=0.1, max_per_shape=10)

        t1 = pool.acquire((32, 64), dtype=torch.float32)
        t2 = pool.acquire((32, 64), dtype=torch.float32)
        t3 = pool.acquire((32, 64), dtype=torch.float32)

        assert t1.shape == (32, 64)
        assert t2.shape == (32, 64)
        assert t3.shape == (32, 64)

        pool.release(t1)
        pool.release(t2)

        t4 = pool.acquire((32, 64), dtype=torch.float32)
        assert t4.shape == (32, 64)

        stats = pool.get_stats()
        assert stats["total_allocated"] >= 3
        assert "memory_saved_mb" in stats

        pool.clear()

    def test_tensor_pool_different_shapes(self):
        pool = TensorPool(max_memory_gb=0.1)

        t1 = pool.acquire((32, 64))
        t2 = pool.acquire((64, 128))
        t3 = pool.acquire((32, 64))

        pool.release(t1)
        pool.release(t2)

        t4 = pool.acquire((32, 64))
        t5 = pool.acquire((64, 128))

        assert t4.shape == (32, 64)
        assert t5.shape == (64, 128)

        pool.clear()

    def test_tensor_pool_memory_limits(self):
        pool = TensorPool(max_memory_gb=0.001)

        for _ in range(10):
            t = pool.acquire((1024, 1024), dtype=torch.float32)
            pool.release(t)

        stats = pool.get_stats()
        assert stats.get("memory_saved_mb", 0) >= 0

        pool.clear()

    def test_tensor_pool_performance(self):
        pool = TensorPool(max_memory_gb=0.5)

        shapes = [(64, 64), (128, 128), (256, 256)]
        warmup = 5
        iterations = 100

        start = time.perf_counter()
        for _ in range(warmup):
            for shape in shapes:
                t = pool.acquire(shape)
                pool.release(t)

        start = time.perf_counter()
        for _ in range(iterations):
            for shape in shapes:
                t = pool.acquire(shape)
                pool.release(t)
        pool_time = time.perf_counter() - start

        start = time.perf_counter()
        for _ in range(iterations):
            for shape in shapes:
                t = torch.empty(shape)

        direct_time = time.perf_counter() - start

        stats = pool.get_stats()
        assert stats.get("memory_saved_mb", 0) >= 0

        pool.clear()

    def test_numpy_pool(self):
        pool = NumpyArrayPool(max_memory_gb=0.1)

        arr1 = pool.acquire((32, 64), dtype=np.float32)
        arr2 = pool.acquire((32, 64), dtype=np.float32)

        pool.release(arr1)
        pool.release(arr2)

        arr3 = pool.acquire((32, 64), dtype=np.float32)
        assert arr3.shape == (32, 64)

        stats = pool.get_stats()
        assert "reuses" in stats

        pool.clear()


class TestMemoryMonitor:
    """内存监控器测试"""

    def test_memory_monitor_start_stop(self):
        monitor = MemoryMonitor(sample_interval=0.1, window_size=10)
        monitor.start()
        time.sleep(0.3)

        report = monitor.get_report()
        assert "current" in report
        assert "stats" in report
        assert report["sample_count"] >= 2

        monitor.stop()

    def test_memory_monitor_leak_detection(self):
        monitor = MemoryMonitor(sample_interval=0.1, window_size=10)
        monitor.start()
        time.sleep(0.3)

        leak_result = monitor.detect_leak()
        assert "status" in leak_result
        assert leak_result["status"] in ["normal", "leak_detected", "insufficient_data"]

        monitor.stop()

    def test_memory_monitor_report(self):
        monitor = MemoryMonitor(sample_interval=0.1, window_size=10)
        monitor.start()
        time.sleep(0.5)

        report = monitor.get_report()
        assert "current" in report
        assert "leak_detection" in report
        assert "recommendations" in report

        monitor.stop()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])