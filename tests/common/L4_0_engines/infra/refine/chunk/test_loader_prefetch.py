# -*- coding: utf-8 -*-
"""P0 流水线自动预取 — ProgressiveChunkLoader 后台预取测试

对齐 FreeToken 的 begin_prefill→prefetch→wait 双缓冲:
  - start_prefetch 启动后台线程
  - load_next 命中预取缓冲时零磁盘 IO
  - wait_prefetch 等待指定分片就绪
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))

import numpy as np
import pytest

from common.L4_0_engines.infra.refine.time.window import TimeWindowManager
from common.L4_0_engines.infra.refine.chunk.loader import ProgressiveChunkLoader


class _CountingLoader(ProgressiveChunkLoader):
    """包装 _load_chunk_file 以统计磁盘读取次数"""

    def __init__(self, shard_dir, window_id, module_name=None, max_loaded_chunks=2):
        super().__init__(shard_dir, window_id, module_name, max_loaded_chunks)
        self.disk_load_calls = 0
        self._orig_load = self._tw._load_chunk_file

        def counting_load(fpath):
            self.disk_load_calls += 1
            return self._orig_load(fpath)

        self._tw._load_chunk_file = counting_load


def _make_loader(tmp_path, n_chunks=3, max_loaded=2, window_id="test_window"):
    """构造带真实分片的 loader"""
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    weights = {}
    for i in range(n_chunks):
        weights[f"w{i}"] = np.array([i + 1.0, i + 2.0, i + 3.0], dtype=np.float32)
    tw.archive("llm_base", weights, custom_window_id=window_id)
    return ProgressiveChunkLoader(str(tmp_path), window_id, "llm_base",
                                  max_loaded_chunks=max_loaded)


def _wait_until(cond, timeout=1.5, step=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(step)
    return False


# ── P0-1: 线程启动 ──

def test_start_prefetch_launches_background_thread(tmp_path):
    loader = _make_loader(tmp_path)
    loader.start_prefetch(interval_s=0.01)
    try:
        assert loader._prefetch_thread is not None
        assert loader._prefetch_thread.is_alive()
    finally:
        loader.stop_prefetch()


def test_load_next_arms_pipeline_and_prefetch_fills_buffer(tmp_path):
    loader = _make_loader(tmp_path, n_chunks=3)
    loader.start_prefetch(interval_s=0.01)
    try:
        loader.load_next(0)  # 记下当前位置，触发预取下一个
        ok = _wait_until(lambda: 1 in loader._prefetch_buffer)
        assert ok, f"预取缓冲未填充，当前 buffer={list(loader._prefetch_buffer.keys())}"
    finally:
        loader.stop_prefetch()


# ── P0-2: 命中预取缓冲零磁盘 IO ──

def test_load_next_hits_prefetch_buffer_without_disk_io(tmp_path):
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    weights = {f"w{i}": np.array([i + 1.0, i + 2.0, i + 3.0], dtype=np.float32)
               for i in range(3)}
    tw.archive("llm_base", weights, custom_window_id="test_window")
    loader = _CountingLoader(str(tmp_path), "test_window", "llm_base",
                             max_loaded_chunks=2)
    loader.start_prefetch(interval_s=0.01)
    try:
        loader.load_next(0)
        assert _wait_until(lambda: 1 in loader._prefetch_buffer)
        calls_before = loader.disk_load_calls
        # 命中预取缓冲，不应再触碰磁盘
        loaded = loader.load_next(1)
        assert loader.disk_load_calls == calls_before, \
            f"命中预取仍触发磁盘读取: {calls_before} -> {loader.disk_load_calls}"
        assert f"w1" in loaded or "layer_0" in loaded
        assert 1 in loader._loaded
    finally:
        loader.stop_prefetch()


# ── P0-3: wait_prefetch 等待就绪 ──

def test_wait_prefetch_returns_true_when_chunk_ready(tmp_path):
    loader = _make_loader(tmp_path, n_chunks=3)
    loader.start_prefetch(interval_s=0.01)
    try:
        loader.load_next(0)
        assert loader.wait_prefetch(1, timeout=1.0) is True
    finally:
        loader.stop_prefetch()


def test_wait_prefetch_returns_false_for_missing_chunk(tmp_path):
    loader = _make_loader(tmp_path, n_chunks=3)
    loader.start_prefetch(interval_s=0.01)
    try:
        assert loader.wait_prefetch(0, timeout=0.1) is False
    finally:
        loader.stop_prefetch()


# ── P0-4: 预测器控制预取目标 ──

def test_custom_predictor_controls_prefetch_target(tmp_path):
    loader = _make_loader(tmp_path, n_chunks=3)
    # 预测器固定返回 chunk 2
    loader.start_prefetch(predictor=lambda cur, k: 2, interval_s=0.01)
    try:
        loader.load_next(0)
        assert _wait_until(lambda: 2 in loader._prefetch_buffer)
        assert 1 not in loader._prefetch_buffer
    finally:
        loader.stop_prefetch()


# ── P0-5: 停止线程 ──

def test_stop_prefetch_stops_thread(tmp_path):
    loader = _make_loader(tmp_path)
    loader.start_prefetch(interval_s=0.01)
    thread = loader._prefetch_thread
    assert thread.is_alive()
    loader.stop_prefetch()
    assert not thread.is_alive()
