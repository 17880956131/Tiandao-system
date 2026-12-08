# -*- coding: utf-8 -*-
"""时间窗分片存储 — 按日/周/月自动分片 + 120GB→500MB切片

核心设计:
  1. 模型文件 (120GB) → 500MB × 240 分片
  2. 实时学习产生的权重 → 按时间窗 (小时/天/周/月) 自动归档分片
  3. 每个分片带时间戳 + SHA256 + 来源标记
  4. 分片历史可追溯: 哪天产的 / 哪个模块产的 / 多大

目录结构:
  weights/time_shards/
    {YYYY-MM-DD}/              ← 时间窗目录 (天)
      {module_name}/
        chunk_0000.nshard      ← 分片 ≤500MB
        chunk_0001.nshard
        ...
        manifest.json          ← 分片索引
        meta.yaml              ← 元数据 (来源/时间/版本)

使用:
  tw = TimeWindowManager("data/weights/time_shards", max_mb=500)
  tw.archive("vision", weights_dict, source="realtime_learn")   # 当天窗口
  total = tw.total_shards()                                     # 总共多少片
  all_w = tw.load_window("2026-06-06")                          # 加载某天的

120GB 示例:
  120 * 1024 / 500 = 245.76 分片 → 自动创建 246 个 .nshard 文件
  每个 ≤500MB, 运行时按需加载, 不在显存的全部留磁盘
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import hashlib
import json
import logging
import mmap
import os
import struct
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._types import TimeChunkMeta, WindowMeta

logger = logging.getLogger("TimeWindow")

MAGIC_TS = b"TWNS"
HEADER_TS = "<4sIIQQ"


class TimeWindowManager(BaseModule):
    """时间窗分片存储管理器

    120GB 模型:
      tw = TimeWindowManager("data/weights/time_shards", 500)
      index = tw.archive_large_model("llm_base", giant_weights_dict)
      # → 自动切成 246 个 500MB 分片, 存入当天窗口

    实时学习 (每天产出):
      tw.archive("vision", today_weights, source="realtime_learn")
      tw.archive("language", today_language_weights)
      # → 自动归档到 YYYY-MM-DD/{module}/chunk_*

    运行时加载:
      chunks = tw.load_window("2026-06-06")     # 加载当天全部
      chunks = tw.load_module_across_windows("vision")  # 跨窗口合并
    """

    def __init__(self, base_dir: str = path_canon.canonicalize("data/weights/time_shards"),
                  max_chunk_mb: int = 500):
        self._base = Path(base_dir)
        self._max_chunk_bytes = max_chunk_mb * 1024 * 1024
        self._max_chunk_mb = max_chunk_mb
        self._base.mkdir(parents=True, exist_ok=True)

    # ── 核心: 分片写入 ──

    def archive(self, module_name: str,
                 weights: Dict[str, np.ndarray],
                 window_type: str = "daily",
                 source: str = "realtime_learn",
                 custom_window_id: str = None) -> WindowMeta:
        """将权重按时间窗分片存储

        Args:
            module_name: 模块名 (vision/language/cognitive/llm_base)
            weights: {param_name: np.ndarray}
            window_type: "hourly" | "daily" | "weekly" | "monthly"
            source: 来源标记
            custom_window_id: 自定义窗口ID (覆盖自动生成)

        Returns:
            WindowMeta 含分片详情
        """
        now = datetime.now()
        window_id = custom_window_id or self._window_id(now, window_type)
        window_start, window_end = self._window_range(now, window_type)

        mod_dir = self._base / window_id / module_name
        mod_dir.mkdir(parents=True, exist_ok=True)

        chunk_id = self._next_chunk_id(mod_dir)
        chunks: List[TimeChunkMeta] = []
        chunk_buf: Dict[str, np.ndarray] = {}
        chunk_bytes = 0

        for name, arr in sorted(weights.items()):
            if chunk_bytes + arr.nbytes > self._max_chunk_bytes and chunk_buf:
                meta = self._write_time_chunk(mod_dir, chunk_id, chunk_buf)
                chunks.append(meta)
                chunk_buf = {}
                chunk_bytes = 0
                chunk_id += 1

            chunk_buf[name] = arr
            chunk_bytes += arr.nbytes

        if chunk_buf:
            meta = self._write_time_chunk(mod_dir, chunk_id, chunk_buf)
            chunks.append(meta)

        total_size_mb = sum(c.size_bytes for c in chunks) / 1e6
        wmeta = WindowMeta(
            window_id=window_id,
            window_type=window_type,
            window_start=window_start.isoformat(),
            window_end=window_end.isoformat(),
            total_chunks=len(chunks),
            total_size_mb=round(total_size_mb, 2),
            chunks=chunks,
            source=source,
            module_name=module_name,
        )

        self._save_manifest(mod_dir, wmeta)
        self._save_window_index(wmeta)

        logger.info("归档 [%s] %s: %s → %d chunks (%.1fMB, source=%s)",
                      window_id, window_type, module_name,
                      len(chunks), total_size_mb, source)
        return wmeta

    def archive_large_model(self, module_name: str,
                              weights: Dict[str, np.ndarray],
                              model_name: str = "large_model") -> WindowMeta:
        """专用于 120GB+ 大模型的分片存储

        120GB / 500MB = 246 chunks
        自动命名窗口: {model_name}_import_{timestamp}
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        window_id = f"{model_name}_import_{ts}"
        return self.archive(module_name, weights,
                             window_type="import",
                             source="large_model_import",
                             custom_window_id=window_id)

    # ── 读取: 按窗口加载 ──

    def load_window(self, window_id: str,
                     module_name: str = None) -> Dict[str, np.ndarray]:
        """加载指定时间窗的所有权重"""
        win_dir = self._base / window_id

        mod_dirs = [win_dir / module_name] if module_name else \
            [d for d in win_dir.iterdir() if d.is_dir()]

        result = {}
        for mod_dir in mod_dirs:
            if not mod_dir.exists():
                continue
            for chunk_file in sorted(mod_dir.glob("chunk_*.nshard")):
                loaded = self._load_chunk_file(chunk_file)
                result.update(loaded)
        return result

    def load_module_across_windows(self, module_name: str,
                                     window_ids: List[str] = None,
                                     max_windows: int = 30) -> Dict[str, np.ndarray]:
        """跨窗口加载同一模块的全部权重 (合并)

        场景: "加载最近30天 vision 模块的所有学习成果"
        """
        if window_ids:
            windows = window_ids
        else:
            windows = self.list_windows()
            windows.sort(reverse=True)
            windows = windows[:max_windows]

        result = {}
        for wid in windows:
            mod_dir = self._base / wid / module_name
            if not mod_dir.exists():
                continue
            for chunk_file in sorted(mod_dir.glob("chunk_*.nshard")):
                loaded = self._load_chunk_file(chunk_file)
                for name, arr in loaded.items():
                    key = f"{wid}/{name}"
                    if name in result:
                        result[key] = (result[name] + arr) / 2.0
                    else:
                        result[key] = arr
        return result

    def load_latest(self, module_name: str) -> Dict[str, np.ndarray]:
        """加载最新时间窗的权重"""
        windows = self.list_windows()
        if not windows:
            return {}
        latest = windows[-1]
        return self.load_window(latest, module_name)

    # ── 读取: 按分片按需加载 (用于运行时渐进加载) ──

    def get_chunk_paths(self, window_id: str,
                          module_name: str) -> List[Path]:
        """获取某窗口某模块的所有分片文件路径 (不加载数据)"""
        mod_dir = self._base / window_id / module_name
        if not mod_dir.exists():
            return []
        return sorted(mod_dir.glob("chunk_*.nshard"))

    def get_manifest(self, window_id: str,
                      module_name: str) -> Optional[WindowMeta]:
        """获取分片元数据 (不加载数据, 用于规划加载策略)"""
        mp = self._base / window_id / module_name / "manifest.json"
        if not mp.exists():
            return None
        with open(mp, "r") as f:
            data = json.load(f)
        return WindowMeta(**{k: v for k, v in data.items()
                              if k in WindowMeta.__dataclass_fields__})

    # ── 查询 ──

    def list_windows(self) -> List[str]:
        """列出所有时间窗"""
        windows = []
        if self._base.exists():
            for d in sorted(self._base.iterdir()):
                if d.is_dir() and d.name not in (".meta", "index"):
                    windows.append(d.name)
        return windows

    def list_modules_in_window(self, window_id: str) -> List[str]:
        """列出某窗口下的所有模块"""
        win_dir = self._base / window_id
        if not win_dir.exists():
            return []
        return sorted(d.name for d in win_dir.iterdir()
                       if d.is_dir() and (d / "manifest.json").exists())

    def total_shards(self) -> int:
        """统计所有分片总数"""
        count = 0
        if self._base.exists():
            for chunk_file in self._base.rglob("chunk_*.nshard"):
                count += 1
        return count

    def total_size_gb(self) -> float:
        """统计总存储大小 (GB)"""
        total = 0
        if self._base.exists():
            for chunk_file in self._base.rglob("chunk_*.nshard"):
                total += chunk_file.stat().st_size
        return round(total / 1e9, 2)

    def stats(self) -> dict:
        """全局统计"""
        windows = self.list_windows()
        total_chunks = self.total_shards()
        modules_set = set()
        for w in windows:
            modules_set.update(self.list_modules_in_window(w))
        return {
            "windows": len(windows),
            "total_chunks": total_chunks,
            "total_gb": self.total_size_gb(),
            "modules": sorted(modules_set),
            "chunks_per_window": round(total_chunks / max(len(windows), 1), 1),
            "max_chunk_mb": self._max_chunk_mb,
        }

    # ── 内部 ──

    def _write_time_chunk(self, mod_dir: Path, chunk_id: int,
                            buf: Dict[str, np.ndarray]) -> TimeChunkMeta:
        fname = f"chunk_{chunk_id:04d}.nshard"
        fpath = mod_dir / fname

        names: List[str] = []
        total_size = 0
        with open(fpath, "wb") as f:
            for name, arr in sorted(buf.items()):
                raw = arr.tobytes()
                ndim = arr.ndim
                dtype_str = str(arr.dtype).encode("utf-8")
                header = struct.pack("<4sIIQQ", b"TWNS", ndim,
                                      len(dtype_str), len(raw),
                                      arr.nbytes)
                f.write(header)
                f.write(struct.pack("<" + "I" * ndim, *arr.shape))
                f.write(dtype_str)
                f.write(raw)
                names.append(name)
                total_size += len(raw)

        h = hashlib.sha256()
        with open(fpath, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)

        return TimeChunkMeta(
            chunk_id=chunk_id,
            file_name=fname,
            size_bytes=total_size,
            total_size_mb=round(total_size / 1e6, 2),
            param_names=names[:10],
            hash=h.hexdigest()[:16],
            created_at=datetime.now().isoformat(),
        )

    def _load_chunk_file(self, fpath: Path) -> Dict[str, np.ndarray]:
        result = {}
        try:
            with open(fpath, "rb") as f:
                while True:
                    header = f.read(struct.calcsize("<4sIIQQ"))
                    if len(header) < struct.calcsize("<4sIIQQ"):
                        break
                    magic, ndim, dtype_len, raw_len, arr_bytes = struct.unpack(
                        "<4sIIQQ", header)
                    if magic != b"TWNS":
                        break
                    shape_data = f.read(4 * ndim)
                    shape = struct.unpack("<" + "I" * ndim, shape_data)
                    dtype_str = f.read(dtype_len).decode("utf-8")
                    raw = f.read(raw_len)
                    arr = np.frombuffer(raw, dtype=np.dtype(dtype_str))
                    if len(shape) > 1 or shape[0] != arr.size:
                        try:
                            arr = arr.reshape(shape)
                        except ValueError as e:
                            logger.warning("_load_chunk_file 执行失败: %s", e)
                    result[f"layer_{len(result)}"] = arr
        except Exception as e:
            logger.debug("chunk load error %s: %s", fpath.name, str(e)[:60])
        return result

    def map_chunk_file(self, fpath: Path
                       ) -> Tuple[Dict[str, np.ndarray], mmap.mmap]:
        """将 .nshard 分片零拷贝映射为虚拟地址空间 (llama.cpp mmap 路线)

        与 _load_chunk_file 的区别:
          - 不把每个数组 f.read(raw_len) 拷贝进内存
          - ndarray 通过 np.frombuffer 共享 mmap 底层, 按需缺页加载
          - 物理内存峰值 ≈ 实际访问的页面, 而非整片大小
          - 多实例可 OS 级 CoW 共享同一份物理页

        Returns:
            (weights_dict, mmap_handle): 调用方必须持有 mmap 引用直至不再使用,
            否则 ndarray 会因映射关闭而悬空。释放时调用 mm.close()。
        """
        try:
            with open(fpath, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError) as e:
            logger.debug("chunk map error %s: %s", fpath.name, str(e)[:60])
            return {}, mmap.mmap(-1, 0)

        result = {}
        offset = 0
        size = len(mm)
        while offset + struct.calcsize(HEADER_TS) <= size:
            try:
                magic, ndim, dtype_len, raw_len, arr_bytes = struct.unpack_from(
                    HEADER_TS, mm, offset)
            except struct.error as e:
                logger.warning("map_chunk_file 执行失败: %s", e)
                break
            offset += struct.calcsize(HEADER_TS)
            if magic != MAGIC_TS:
                break
            shape_data = mm[offset:offset + 4 * ndim]
            shape = struct.unpack("<" + "I" * ndim, shape_data)
            offset += 4 * ndim
            dtype_str = mm[offset:offset + dtype_len].decode("utf-8")
            offset += dtype_len
            dt = np.dtype(dtype_str)
            count = arr_bytes // dt.itemsize if dt.itemsize else 0
            arr = np.frombuffer(mm, dtype=dt, count=count, offset=offset)
            if len(shape) > 1 or shape[0] != arr.size:
                try:
                    arr = arr.reshape(shape)
                except ValueError as e:
                    logger.warning("map_chunk_file 执行失败: %s", e)
            result[f"layer_{len(result)}"] = arr
            offset += raw_len
        return result, mm

    def _next_chunk_id(self, mod_dir: Path) -> int:
        existing = list(mod_dir.glob("chunk_*.nshard"))
        if not existing:
            return 0
        ids = []
        for f in existing:
            try:
                ids.append(int(f.stem.split("_")[1]))
            except (IndexError, ValueError) as e:
                logger.warning("_next_chunk_id 执行失败: %s", e)
        return max(ids) + 1 if ids else 0

    def _save_manifest(self, mod_dir: Path, wmeta: WindowMeta):
        data = {
            "window_id": wmeta.window_id,
            "window_type": wmeta.window_type,
            "window_start": wmeta.window_start,
            "window_end": wmeta.window_end,
            "total_chunks": wmeta.total_chunks,
            "total_size_mb": wmeta.total_size_mb,
            "source": wmeta.source,
            "module_name": wmeta.module_name,
            "chunks": [{"chunk_id": c.chunk_id, "file_name": c.file_name,
                         "size_bytes": c.size_bytes,
                         "total_size_mb": c.total_size_mb,
                         "param_names": c.param_names,
                         "hash": c.hash, "created_at": c.created_at}
                       for c in wmeta.chunks],
        }
        with open(mod_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _save_window_index(self, wmeta: WindowMeta):
        idx_dir = self._base / ".meta"
        idx_dir.mkdir(parents=True, exist_ok=True)
        idx_file = idx_dir / "window_index.json"
        index = {}
        if idx_file.exists():
            with open(idx_file, "r") as f:
                index = json.load(f)
        index[wmeta.window_id] = {
            "window_type": wmeta.window_type,
            "window_start": wmeta.window_start,
            "window_end": wmeta.window_end,
            "total_chunks": wmeta.total_chunks,
            "total_size_mb": wmeta.total_size_mb,
            "source": wmeta.source,
            "module_name": wmeta.module_name,
            "updated_at": datetime.now().isoformat(),
        }
        with open(idx_file, "w") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _window_id(now: datetime, window_type: str) -> str:
        if window_type == "hourly":
            return now.strftime("%Y-%m-%d_H%H")
        elif window_type == "weekly":
            iso = now.isocalendar()
            return f"{now.year}-W{iso[1]:02d}"
        elif window_type == "monthly":
            return now.strftime("%Y-%m")
        else:
            return now.strftime("%Y-%m-%d")

    @staticmethod
    def _window_range(now: datetime, window_type: str) -> Tuple[datetime, datetime]:
        if window_type == "hourly":
            start = now.replace(minute=0, second=0, microsecond=0)
            return start, start + timedelta(hours=1)
        elif window_type == "weekly":
            start = now - timedelta(days=now.weekday())
            start = start.replace(hour=0, minute=0, second=0, microsecond=0)
            return start, start + timedelta(days=7)
        elif window_type == "monthly":
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            if now.month == 12:
                end = now.replace(year=now.year + 1, month=1, day=1)
            else:
                end = now.replace(month=now.month + 1, day=1)
            return start, end
        else:
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            return start, start + timedelta(days=1)


def compute_shard_plan(model_size_gb: float,
                        max_chunk_mb: int = 500) -> dict:
    """计算分片计划: 120GB → 246 chunks

    Returns:
        {chunks_needed: 246, chunk_mb: 500, total_gb: 120,
         gpu_4x80: 4, memory_utilization: 0.75}
    """
    chunks = int(model_size_gb * 1024 / max_chunk_mb) + 1
    return {
        "chunks_needed": chunks,
        "chunk_size_mb": max_chunk_mb,
        "total_size_gb": model_size_gb,
        "gpus_needed_80gb": max(1, int(model_size_gb / (80 * 0.75)) + 1),
        "estimated_load_time_ssd_s": round(chunks * 0.05, 1),
        "estimated_peak_memory_gb": round(max_chunk_mb * 3 / 1024, 1),
        "can_fit_consumer_gpu": model_size_gb <= 24,
    }

