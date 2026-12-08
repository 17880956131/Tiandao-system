# -*- coding: utf-8 -*-
"""P1 低内存流式加载 — mmap 零拷贝加载器测试

对齐 llama.cpp 的内核级 mmap 路线 (设计文档 4.5 方案 D):
  - TimeWindowManager.map_chunk_file 将 .nshard 映射为虚拟地址空间
  - ndarray 共享文件物理页, 不整片拷贝进内存 (零拷贝)
  - 物理内存按需缺页加载, 峰值 ≈ 实际访问的页面而非整片
  - 淘汰/释放时关闭 mmap 释放映射

训练路径 (ProgressiveChunkLoader + _load_chunk_file) 保持不变。
"""
import mmap
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))

import numpy as np
import pytest

from common.L4_0_engines.infra.refine.time.window import TimeWindowManager
from common.L4_0_engines.infra.refine.chunk.loader import ProgressiveChunkLoader
from common.L4_0_engines.infra.refine.chunk.loader import MmapChunkLoader


def _is_mmap_backed(arr: np.ndarray) -> bool:
    """沿 .base 引用链判断数组底层是否为 mmap 映射 (零拷贝证据).

    零拷贝时 np.frombuffer(mmap) 的 base 链为:
      ndarray -> memoryview -> mmap.mmap (经 memoryview.obj 指向原 mmap)
    """
    seen = set()
    obj: object = arr
    while obj is not None:
        if id(obj) in seen:
            return False
        seen.add(id(obj))
        if isinstance(obj, mmap.mmap):
            return True
        if isinstance(obj, np.ndarray):
            obj = obj.base
        elif isinstance(obj, memoryview):
            obj = obj.obj
        else:
            obj = getattr(obj, "base", None)
    return False


def _make_weights(n_chunks=3):
    weights = {}
    for i in range(n_chunks):
        # 每参数 100_000 float32 ≈ 400KB, 使 MB 粒度统计可读 (不会被 round 吞掉)
        weights[f"w{i}"] = np.linspace(i + 1.0, i + 3.0, 100_000,
                                       dtype=np.float32)
    return weights


def _seed_window(tmp_path, n_chunks=3, window_id="test_window"):
    """把 mmap_mod 权重归档进 window (max_chunk_mb=1e-6 → 每参数独立分片)."""
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    tw.archive("mmap_mod", _make_weights(n_chunks), custom_window_id=window_id)
    return str(tmp_path)


def _first_chunk_path(tmp_path, window_id="test_window", n_chunks=3):
    _seed_window(tmp_path, n_chunks, window_id)
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    paths = tw.get_chunk_paths(window_id, "mmap_mod")
    return paths[0]


# ── WM-1: map_chunk_file 零拷贝映射 ──

def test_map_chunk_file_returns_zero_copy_views(tmp_path):
    fpath = _first_chunk_path(tmp_path)
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    weights, mm = tw.map_chunk_file(fpath)
    assert mm is not None
    assert not mm.closed
    assert len(weights) > 0
    for name, arr in weights.items():
        assert _is_mmap_backed(arr), \
            f"{name} 未共享 mmap 底层 (非零拷贝): base={type(arr.base)}"


def test_map_chunk_file_values_match_disk(tmp_path):
    fpath = _first_chunk_path(tmp_path)
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    weights, mm = tw.map_chunk_file(fpath)
    loaded = tw._load_chunk_file(fpath)  # 传统整体读入
    assert sorted(weights.keys()) == sorted(loaded.keys())
    for name in loaded:
        np.testing.assert_array_equal(weights[name], loaded[name])


def test_map_chunk_file_invalid_magic_returns_empty(tmp_path):
    bad = tmp_path / "bad.nshard"
    bad.write_bytes(b"XXXX" + b"\x00" * 32)
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    weights, mm = tw.map_chunk_file(bad)
    assert weights == {}
    assert mm is not None


def test_map_chunk_file_closes_after_dropping_views(tmp_path):
    """mmap 生命周期: 丢弃所有 zero-copy 视图后才能关闭 (llama.cpp 语义)."""
    fpath = _first_chunk_path(tmp_path)
    tw = TimeWindowManager(str(tmp_path), max_chunk_mb=1e-6)
    weights, mm = tw.map_chunk_file(fpath)
    assert not mm.closed
    weights.clear()          # 丢弃数组视图
    mm.close()
    assert mm.closed


# ── WM-2: map_chunk_file 多参数分片解析 ──

def test_map_chunk_file_parses_multi_param_shard(tmp_path):
    # 默认 500MB → 3 参数合并进同一分片, 用于验证多参数解析
    tw = TimeWindowManager(str(tmp_path))
    weights = {
        "a": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        "b": np.array([5, 6, 7], dtype=np.int32),
        "c": np.array([True, False], dtype=bool),
    }
    tw.archive("multi_mod", weights, custom_window_id="multi_window")
    fpath = tw.get_chunk_paths("multi_window", "multi_mod")[0]
    mapped, mm = tw.map_chunk_file(fpath)
    assert len(mapped) == 3
    np.testing.assert_array_equal(mapped["layer_0"], weights["a"])
    np.testing.assert_array_equal(mapped["layer_1"], weights["b"])
    np.testing.assert_array_equal(mapped["layer_2"], weights["c"])
    assert _is_mmap_backed(mapped["layer_0"])


# ── ML-1: MmapChunkLoader 加载零拷贝 ──

def test_mmap_loader_load_next_zero_copy(tmp_path):
    _seed_window(tmp_path)
    loader = MmapChunkLoader(str(tmp_path), "test_window", "mmap_mod",
                             max_loaded_chunks=2)
    weights = loader.load_next(0)
    assert len(weights) > 0
    for name, arr in weights.items():
        assert _is_mmap_backed(arr), f"{name} 未映射 (应零拷贝)"
    assert loader.is_mapped(0)


def test_mmap_loader_values_match_progressive(tmp_path):
    _seed_window(tmp_path)
    mmap_loader = MmapChunkLoader(str(tmp_path), "test_window",
                                  "mmap_mod", max_loaded_chunks=3)
    prog_loader = ProgressiveChunkLoader(str(tmp_path), "test_window",
                                         "mmap_mod", max_loaded_chunks=3)
    for cid in range(mmap_loader.total_chunks):
        a = mmap_loader.load_next(cid)
        b = prog_loader.load_next(cid)
        assert sorted(a.keys()) == sorted(b.keys())
        for name in b:
            np.testing.assert_array_equal(a[name], b[name])


# ── ML-2: mmap 生命周期管理 ──

def test_mmap_loader_eviction_closes_old_mmap(tmp_path):
    _seed_window(tmp_path)
    loader = MmapChunkLoader(str(tmp_path), "test_window", "mmap_mod",
                             max_loaded_chunks=2)
    loader.load_next(0)
    loader.load_next(1)
    loader.load_next(2)  # 触发 LRU 淘汰, 应关闭 chunk 0 的 mmap
    assert loader.is_mapped(0) is False
    assert loader.is_mapped(2) is True


def test_release_closes_mmap(tmp_path):
    _seed_window(tmp_path)
    loader = MmapChunkLoader(str(tmp_path), "test_window", "mmap_mod",
                             max_loaded_chunks=3)
    loader.load_next(0)
    assert loader.is_mapped(0)
    loader.release(0)
    assert loader.is_mapped(0) is False


def test_release_all_closes_all_mmaps(tmp_path):
    _seed_window(tmp_path)
    loader = MmapChunkLoader(str(tmp_path), "test_window", "mmap_mod",
                             max_loaded_chunks=3)
    loader.load_next(0)
    loader.load_next(1)
    assert loader.mapped_chunks == 2
    loader.release_all()
    assert loader.mapped_chunks == 0


# ── ML-3: 统计 ──

def test_mmap_loader_stats_report_mapped(tmp_path):
    _seed_window(tmp_path)
    loader = MmapChunkLoader(str(tmp_path), "test_window", "mmap_mod",
                             max_loaded_chunks=3)
    loader.load_next(0)
    loader.load_next(1)
    stats = loader.get_stats()
    assert stats["mapped_chunks"] == 2
    assert "mapped_memory_mb" in stats
    assert stats["mapped_memory_mb"] > 0


# ── ML-4: 流式与渐进加载器行为一致 ──

def test_mmap_loader_stream_matches_progressive(tmp_path):
    _seed_window(tmp_path)
    mmap_loader = MmapChunkLoader(str(tmp_path), "test_window",
                                  "mmap_mod", max_loaded_chunks=3)
    prog_loader = ProgressiveChunkLoader(str(tmp_path), "test_window",
                                         "mmap_mod", max_loaded_chunks=3)
    mmap_weights = [w for w in mmap_loader.stream(cycles=1)]
    prog_weights = [w for w in prog_loader.stream(cycles=1)]
    assert len(mmap_weights) == len(prog_weights)
    for a, b in zip(mmap_weights, prog_weights):
        for name in b:
            np.testing.assert_array_equal(a[name], b[name])
