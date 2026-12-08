# -*- coding: utf-8 -*-
"""运行时渐进分片加载器 — 按需加载 + 后台精炼 + 热替换

核心:
  1. 120GB 模型 → 246 个 500MB 分片 → 运行时只加载 3~5 片 (1.5~2.5GB)
  2. 当前分片用完 → 自动加载下一个 → 上一个释放 → 内存永远控制在 3 片以内
  3. 后台精炼线程: 空闲时对已加载分片执行剪枝/量化/压缩
  4. 热替换: 精炼后的小版本自动替换原始版本

用法:
  loader = ProgressiveChunkLoader("data/weights/time_shards", "llm_base_import_20260606")
  for step in range(num_steps):
      chunk_id = step % loader.total_chunks
      weights = loader.load_next(chunk_id)       # 加载当前分片
      result = model.forward(input, weights)      # 使用
      loader.release(chunk_id)                    # 释放内存

  或全自动流式:
  for weights_slice in loader.stream():
      result = process(weights_slice)
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import hashlib
import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import numpy as np

from ..time.window import TimeWindowManager, TimeChunkMeta
from ..pipeline import RefinePipeline, RefineConfig

logger = logging.getLogger("ChunkLoader")


class ProgressiveChunkLoader(BaseModule):
    """运行时渐进分片加载器

    流式加载巨大模型:
      120GB 模型 → 246 分片
      运行时: 当前片 + 下一片 + 前一片 = 最大 1.5GB 显存
      加载: SSD顺序读 ~0.05s/片
      释放: 显存回收 (不是磁盘删除, 只是从内存中释放)
    """

    def __init__(self, shard_dir: str, window_id: str,
                  module_name: str = None,
                  max_loaded_chunks: int = 3):
        self._tw = TimeWindowManager(shard_dir)
        self._window_id = window_id
        self._module_name = module_name

        if module_name is None:
            modules = self._tw.list_modules_in_window(window_id)
            self._module_name = modules[0] if modules else "unknown"

        self._chunk_paths = self._tw.get_chunk_paths(
            window_id, self._module_name)
        self._total_chunks = len(self._chunk_paths)
        self._max_loaded = max_loaded_chunks

        self._loaded: OrderedDict[int, Dict[str, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()
        self._stats = {"loaded_count": 0, "released_count": 0,
                        "total_bytes_loaded": 0, "peak_memory_gb": 0.0}
        self._refine_thread: Optional[threading.Thread] = None
        self._refine_stop = threading.Event()

        # ── P0 流水线自动预取 (对齐 FreeToken begin_prefill→prefetch→wait) ──
        self._last_chunk_id: Optional[int] = None       # 最近一次访问的分片
        self._prefetch_buffer: Dict[int, Dict[str, np.ndarray]] = {}
        self._prefetch_lock = threading.Lock()          # 保护预取缓冲
        self._prefetch_stop = threading.Event()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_predictor: Optional[Callable[[int, int], int]] = None
        self._prefetch_lookahead = 1
        self._prefetch_interval = 0.01
        self._prefetch_stats = {"prefetched_count": 0, "prefetch_hits": 0}

    @property
    def total_chunks(self) -> int:
        return self._total_chunks

    @property
    def loaded_chunks(self) -> int:
        return len(self._loaded)

    # ── 核心 API ──

    def load_next(self, chunk_id: int) -> Dict[str, np.ndarray]:
        """加载下一个分片, 同时释放最老的

        调用模式 (训练/推理循环):
          for step in range(1000):
              chunk_id = step % loader.total_chunks
              weights = loader.load_next(chunk_id)
              output = model(weights, x)
              # weights 自动在内存中, load_next 自动释放旧分片
        """
        with self._lock:
            self._last_chunk_id = chunk_id
            if chunk_id in self._loaded:
                self._loaded.move_to_end(chunk_id)
                self._stats["loaded_count"] += 1
                return self._loaded[chunk_id]

            # 命中预取缓冲 → 零磁盘 IO
            claimed = None
            with self._prefetch_lock:
                if chunk_id in self._prefetch_buffer:
                    claimed = self._prefetch_buffer.pop(chunk_id)
            if claimed is not None:
                while len(self._loaded) >= self._max_loaded:
                    old_id, _ = self._loaded.popitem(last=False)
                    self._stats["released_count"] += 1
                self._loaded[chunk_id] = claimed
                self._loaded.move_to_end(chunk_id)
                self._stats["loaded_count"] += 1
                self._prefetch_stats["prefetch_hits"] += 1
                return claimed

            while len(self._loaded) >= self._max_loaded:
                old_id, _ = self._loaded.popitem(last=False)
                self._stats["released_count"] += 1

            if chunk_id < len(self._chunk_paths):
                fpath = self._chunk_paths[chunk_id]
                loaded = self._tw._load_chunk_file(fpath)
                self._loaded[chunk_id] = loaded
                self._stats["loaded_count"] += 1
                self._stats["total_bytes_loaded"] += fpath.stat().st_size

                peak = self._stats["total_bytes_loaded"] / 1e9
                self._stats["peak_memory_gb"] = max(
                    self._stats["peak_memory_gb"],
                    sum(fp.stat().st_size for fp in self._chunk_paths[:chunk_id + 1]
                         if fp.exists()) / 1e9 * 3 / self._total_chunks)

                return loaded

            return {}

    def load_range(self, start_id: int, end_id: int
                    ) -> Dict[str, np.ndarray]:
        """预加载一段分片范围 (用于大 batch 推理)"""
        result = {}
        for cid in range(start_id, min(end_id, self._total_chunks)):
            chunk = self.load_next(cid)
            for name, arr in chunk.items():
                result[f"c{cid}_{name}"] = arr
        return result

    def release(self, chunk_id: int):
        """显式释放分片"""
        with self._lock:
            if chunk_id in self._loaded:
                del self._loaded[chunk_id]
                self._stats["released_count"] += 1

    def release_all(self):
        """释放所有已加载的分片"""
        with self._lock:
            self._loaded.clear()
            self._stats["released_count"] += self._total_chunks
        with self._prefetch_lock:
            self._prefetch_buffer.clear()

    def preload_next(self, current_id: int) -> bool:
        """预取下一个分片到内存 (CPU 流水线方式)"""
        next_id = (current_id + 1) % self._total_chunks
        if next_id not in self._loaded:
            fpath = self._chunk_paths[next_id]
            if fpath.exists():
                self._loaded[next_id] = self._tw._load_chunk_file(fpath)
                return True
        return False

    # ── P0 流水线自动预取 (begin_prefill → prefetch → wait) ──

    def start_prefetch(self, predictor: Callable[[int, int], int] = None,
                        lookahead: int = 1, interval_s: float = 0.01):
        """启动后台预取线程

        对齐 FreeToken 的 begin_prefill→prefetch→wait 双缓冲:
          1. 调用方 load_next(current) 记下当前位置
          2. 后台线程连续预取预测器给出的后续分片
          3. 下次 load_next(next) 命中预取缓冲 → 零磁盘 IO

        Args:
            predictor: (current_id, offset) → chunk_id 的预测函数,
                       默认按序推进 (current+offset) % total_chunks
            lookahead: 每次向前预取的步数
            interval_s: 预取间隔 (秒), 0 表示无间隔全速预取
        """
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            return

        self._prefetch_predictor = predictor or (
            lambda cur, k: (cur + k) % self._total_chunks)
        self._prefetch_lookahead = max(1, lookahead)
        self._prefetch_interval = interval_s
        self._prefetch_stop.clear()

        def _worker():
            while not self._prefetch_stop.is_set():
                try:
                    self._prefetch_ahead()
                except Exception as e:
                    logger.debug("后台预取异常: %s", str(e)[:80])
                if self._prefetch_interval > 0:
                    self._prefetch_stop.wait(self._prefetch_interval)

        self._prefetch_thread = threading.Thread(
            target=_worker, daemon=True, name="prefetch_worker")
        self._prefetch_thread.start()

    def _prefetch_ahead(self):
        """后台线程: 按预测器预取后续分片到缓冲"""
        with self._lock:
            base = self._last_chunk_id
            total = self._total_chunks
        if base is None or total == 0:
            return

        with self._prefetch_lock:
            for offset in range(1, self._prefetch_lookahead + 1):
                nid = self._prefetch_predictor(base, offset) % total
                if nid in self._loaded or nid in self._prefetch_buffer:
                    continue
                if nid < len(self._chunk_paths):
                    fpath = self._chunk_paths[nid]
                    if fpath.exists():
                        try:
                            loaded = self._tw._load_chunk_file(fpath)
                            self._prefetch_buffer[nid] = loaded
                            self._prefetch_stats["prefetched_count"] += 1
                        except Exception as e:
                            logger.debug("预取 chunk_%04d 异常: %s",
                                         nid, str(e)[:60])

    def wait_prefetch(self, chunk_id: int,
                       timeout: float = 1.0) -> bool:
        """等待指定分片进入预取缓冲或已加载

        Returns:
            True 表示分片已就绪 (缓冲/已加载)；超时返回 False
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._prefetch_lock:
                if chunk_id in self._prefetch_buffer:
                    return True
            with self._lock:
                if chunk_id in self._loaded:
                    return True
            if self._prefetch_stop.is_set():
                return False
            time.sleep(0.01)
        return False

    def prefetch_done(self, chunk_id: int) -> bool:
        """查询分片是否已预取就绪 (非阻塞)"""
        with self._prefetch_lock:
            if chunk_id in self._prefetch_buffer:
                return True
        with self._lock:
            return chunk_id in self._loaded

    def stop_prefetch(self):
        """停止后台预取线程"""
        self._prefetch_stop.set()
        if self._prefetch_thread:
            self._prefetch_thread.join(timeout=5)
            self._prefetch_thread = None

    # ── 流式迭代 ──

    def stream(self, cycles: int = 1) -> Generator[Dict[str, np.ndarray], None, None]:
        """流式迭代所有分片

        for weights in loader.stream(cycles=3):
            result = process(weights)
        """
        for cycle in range(cycles):
            for chunk_id in range(self._total_chunks):
                weights = self.load_next(chunk_id)
                if weights:
                    yield weights

    def stream_range(self, start_pct: float, end_pct: float):
        """按百分比范围流式加载"""
        start = int(start_pct * self._total_chunks)
        end = int(end_pct * self._total_chunks)
        if end <= start:
            end = min(start + 1, self._total_chunks)
        for cid in range(start, end):
            weights = self.load_next(cid)
            if weights:
                yield cid, weights

    # ── 后台精炼 ──

    def start_background_refine(self, interval_s: float = 60.0):
        """启动后台精炼线程

        空闲时自动对已加载的分片执行:
          剪枝(去冗余) → 量化(FP16) → 压缩(gzip)
        精炼后的小版本自动写回磁盘, 下次加载自动使用
        """
        if self._refine_thread and self._refine_thread.is_alive():
            return

        self._refine_stop.clear()

        def _refine_worker():
            while not self._refine_stop.is_set():
                time.sleep(interval_s)
                try:
                    self._refine_idle_chunks()
                except Exception as e:
                    logger.debug("后台精炼异常: %s", str(e)[:80])

        self._refine_thread = threading.Thread(
            target=_refine_worker, daemon=True, name="refine_worker")
        self._refine_thread.start()
        logger.info("后台精炼线程已启动 (每 %.0fs)", interval_s)

    def _refine_idle_chunks(self):
        """精炼当前已加载但不在使用中的分片"""
        with self._lock:
            if len(self._loaded) < self._max_loaded:
                return

            oldest_id = next(iter(self._loaded))
            weights = self._loaded[oldest_id]

        try:
            refine = RefinePipeline(RefineConfig(), project_root=".")
            report = refine.run(direct_weights=weights)
            if report.status == "ok":
                logger.info("后台精炼 chunk_%04d: %.1f→%.1fMB (-%.1f%%)",
                             oldest_id, report.source_size_mb,
                             report.refined_size_mb, report.reduction_pct)
        except Exception as e:
            logger.debug("_refine_idle_chunks 执行失败: %s", e)
            import traceback; import logging
            get_logger("refine").debug('skip: %s', traceback.format_exc()[-120:])
    def stop_refine(self):
        self._refine_stop.set()
        if self._refine_thread:
            self._refine_thread.join(timeout=5)

    # ── 统计 ──

    def get_stats(self) -> dict:
        return {
            **self._stats,
            "total_chunks": self._total_chunks,
            "loaded_now": self.loaded_chunks,
            "prefetch_buffer_now": len(self._prefetch_buffer),
            "prefetched_count": self._prefetch_stats["prefetched_count"],
            "prefetch_hits": self._prefetch_stats["prefetch_hits"],
            "prefetch_active": bool(self._prefetch_thread
                                    and self._prefetch_thread.is_alive()),
            "max_loaded": self._max_loaded,
            "memory_mb_now": round(sum(
                sum(a.nbytes for a in w.values())
                for w in self._loaded.values()) / 1e6, 2),
        }

    def chunk_info(self, chunk_id: int) -> Optional[dict]:
        fpath = self._chunk_paths[chunk_id] if chunk_id < len(self._chunk_paths) else None
        if fpath and fpath.exists():
            return {
                "id": chunk_id, "path": str(fpath),
                "size_mb": round(fpath.stat().st_size / 1e6, 2),
                "loaded": chunk_id in self._loaded,
            }
        return None

    def get_manifest(self) -> Optional[dict]:
        meta = self._tw.get_manifest(self._window_id, self._module_name)
        if meta:
            return {
                "window_id": meta.window_id,
                "total_chunks": meta.total_chunks,
                "total_size_mb": meta.total_size_mb,
                "module": meta.module_name,
                "source": meta.source,
            }
        return None


class MmapChunkLoader(ProgressiveChunkLoader):
    """推理路径低内存加载器 — mmap 零拷贝映射 (llama.cpp 路线)

    与 ProgressiveChunkLoader 的差异:
      - 分片经 TimeWindowManager.map_chunk_file 映射为虚拟地址空间
      - ndarray 通过 np.frombuffer 共享文件物理页, 不整片拷贝进内存
      - 物理内存按需缺页加载, 峰值 ≈ 实际访问的页面
      - 多实例可 OS 级 CoW 共享同一份物理页 (符合方案 E)

    生命周期: load_next 持有 mmap 引用, 淘汰/释放时 close 释放映射。
    训练路径 (ProgressiveChunkLoader) 保持不变。
    """

    def __init__(self, shard_dir: str, window_id: str,
                  module_name: str = None, max_loaded_chunks: int = 3):
        super().__init__(shard_dir, window_id, module_name, max_loaded_chunks)
        # chunk_id -> mmap.mmap 句柄, 防止 ndarray 悬空
        self._mmaps: Dict[int, Any] = {}

    # ── 核心: mmap 映射 ──

    def _map_chunk(self, chunk_id: int) -> Dict[str, np.ndarray]:
        fpath = self._chunk_paths[chunk_id]
        weights, mm = self._tw.map_chunk_file(fpath)
        if mm is not None and not mm.closed and weights:
            self._mmaps[chunk_id] = mm
        elif mm is not None and not mm.closed:
            try:
                mm.close()
            except Exception as e:
                logger.warning("_map_chunk 执行失败: %s", e)
        return weights

    def _close_mmap(self, chunk_id: int):
        mm = self._mmaps.pop(chunk_id, None)
        if mm is not None:
            try:
                mm.close()
            except Exception as e:
                logger.warning("_close_mmap 执行失败: %s", e)

    def is_mapped(self, chunk_id: int) -> bool:
        """chunk 是否持有活跃 mmap 映射"""
        return chunk_id in self._mmaps

    @property
    def mapped_chunks(self) -> int:
        """当前持有的 mmap 映射数量"""
        return len(self._mmaps)

    # ── 覆写加载路径 (零拷贝 + 淘汰时关闭 mmap) ──

    def load_next(self, chunk_id: int) -> Dict[str, np.ndarray]:
        with self._lock:
            self._last_chunk_id = chunk_id
            if chunk_id in self._loaded:
                self._loaded.move_to_end(chunk_id)
                self._stats["loaded_count"] += 1
                return self._loaded[chunk_id]

            claimed = None
            with self._prefetch_lock:
                if chunk_id in self._prefetch_buffer:
                    claimed = self._prefetch_buffer.pop(chunk_id)
            if claimed is not None:
                while len(self._loaded) >= self._max_loaded:
                    old_id, evicted = self._loaded.popitem(last=False)
                    del evicted  # 释放 zero-copy 视图后才能关闭 mmap
                    self._close_mmap(old_id)
                    self._stats["released_count"] += 1
                self._loaded[chunk_id] = claimed
                self._loaded.move_to_end(chunk_id)
                self._stats["loaded_count"] += 1
                self._prefetch_stats["prefetch_hits"] += 1
                return claimed

            while len(self._loaded) >= self._max_loaded:
                old_id, evicted = self._loaded.popitem(last=False)
                del evicted  # 释放 zero-copy 视图后才能关闭 mmap
                self._close_mmap(old_id)
                self._stats["released_count"] += 1

            if chunk_id < len(self._chunk_paths):
                loaded = self._map_chunk(chunk_id)
                self._loaded[chunk_id] = loaded
                self._stats["loaded_count"] += 1
                self._stats["total_bytes_loaded"] += \
                    self._chunk_paths[chunk_id].stat().st_size

                peak = self._stats["total_bytes_loaded"] / 1e9
                self._stats["peak_memory_gb"] = max(
                    self._stats["peak_memory_gb"],
                    sum(fp.stat().st_size for fp in self._chunk_paths[:chunk_id + 1]
                         if fp.exists()) / 1e9 * 3 / self._total_chunks)
                return loaded

            return {}

    def _prefetch_ahead(self):
        """后台线程: 按预测器 mmap 映射后续分片到缓冲"""
        with self._lock:
            base = self._last_chunk_id
            total = self._total_chunks
        if base is None or total == 0:
            return

        with self._prefetch_lock:
            for offset in range(1, self._prefetch_lookahead + 1):
                nid = self._prefetch_predictor(base, offset) % total
                if nid in self._loaded or nid in self._prefetch_buffer:
                    continue
                if nid < len(self._chunk_paths):
                    fpath = self._chunk_paths[nid]
                    if fpath.exists():
                        try:
                            loaded = self._tw.map_chunk_file(fpath)
                            weights, mm = loaded
                            if mm is not None and not mm.closed and weights:
                                self._mmaps[nid] = mm
                                self._prefetch_buffer[nid] = weights
                                self._prefetch_stats["prefetched_count"] += 1
                            else:
                                try:
                                    mm.close()
                                except Exception as e:
                                    logger.warning("_prefetch_ahead 执行失败: %s", e)
                        except Exception as e:
                            logger.debug("预取 chunk_%04d 异常: %s",
                                         nid, str(e)[:60])

    def release(self, chunk_id: int):
        """显式释放分片并关闭对应 mmap"""
        with self._lock:
            if chunk_id in self._loaded:
                evicted = self._loaded.pop(chunk_id)
                del evicted  # 释放 zero-copy 视图后才能关闭 mmap
                self._stats["released_count"] += 1
            self._close_mmap(chunk_id)

    def release_all(self):
        """释放所有已加载分片并关闭全部 mmap"""
        with self._lock:
            self._loaded.clear()
            self._stats["released_count"] += self._total_chunks
        with self._prefetch_lock:
            self._prefetch_buffer.clear()
        for cid in list(self._mmaps):
            self._close_mmap(cid)

    def get_stats(self) -> dict:
        s = super().get_stats()
        s["mapped_chunks"] = len(self._mmaps)
        s["mapped_memory_mb"] = round(sum(
            self._chunk_paths[c].stat().st_size for c in self._mmaps
            if c < len(self._chunk_paths)) / 1e6, 2)
        return s

