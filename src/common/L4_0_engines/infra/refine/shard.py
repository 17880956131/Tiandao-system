# -*- coding: utf-8 -*-
"""参数分片管理器 — 大权重→小分片 + 元数据 + 按需加载

核心设计:
  1. 单体权重文件 (GB级) → 按层/按模块切分为 ≤500MB 分片
  2. 每个分片独立 hash 校验、独立热替换
  3. 运行时按需加载——只加载当前任务需要的分片
  4. 分片可并行下载、断点续传

目录结构:
  weights/
    shards/
      {module_name}/
        chunk_{0000}.nshard     ← 分片数据 (≤500MB)
        manifest.json           ← 分片索引 (chunk→shape+dtype+hash)
        version.txt             ← 版本号

与传统大模型的差异:
  传统: model.safetensors (几百GB单体)
  天道: weights/shards/vision/chunk_0000.nshard (500MB可独立加载)

用法:

  from common.L4_0_engines.infra.refine import WeightSharder, ShardIndex
  sharder = WeightSharder("data/weights/shards", max_mb=500)
  sharder.shard("vision", weights_dict)        # 分片
  chunk = sharder.load_chunk("vision", 0)      # 按需加载单分片
  all_w = sharder.load_module("vision")         # 加载整个模块
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.refine_shard_types import ChunkMeta

import hashlib
import json
import logging
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("Sharder")

MAGIC = b"NSHD"
VERSION = 1
HEADER_FMT = "<4sIHHQ"


@dataclass
class ShardIndex:
    module_name: str
    total_chunks: int
    total_size_mb: float
    chunks: List[ChunkMeta] = field(default_factory=list)
    created_at: str = ""
    source_width: int = 0
    max_chunk_mb: int = 500

    def to_dict(self) -> dict:
        return {
            "module": self.module_name,
            "total_chunks": self.total_chunks,
            "total_size_mb": round(self.total_size_mb, 2),
            "created_at": self.created_at,
            "source_width": self.source_width,
            "max_chunk_mb": self.max_chunk_mb,
            "chunks": [{"id": c.chunk_id, "file": c.file_name,
                         "size_bytes": c.size_bytes, "shape": list(c.shape),
                         "dtype": c.dtype, "hash": c.hash, "name": c.name}
                       for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ShardIndex":
        idx = cls(
            module_name=data["module"],
            total_chunks=data["total_chunks"],
            total_size_mb=data["total_size_mb"],
            created_at=data.get("created_at", ""),
            source_width=data.get("source_width", 0),
            max_chunk_mb=data.get("max_chunk_mb", 500),
        )
        for c in data.get("chunks", []):
            idx.chunks.append(ChunkMeta(
                chunk_id=c["id"], file_name=c["file"],
                size_bytes=c["size_bytes"], shape=tuple(c["shape"]),
                dtype=c["dtype"], hash=c["hash"], name=c.get("name", "")))
        return idx


class WeightSharder(BaseModule):
    """大权重分片管理器

    单体 GB 级权重 → 500MB 分片 (nshard 格式)
    每个分片: MAGIC(4B) + version(2B) + reserved(2B) + total_chunks(4B)
              + chunk_id(4B) + ndim(2B) + dtype_len(2B)
              + shape[] + dtype[] + raw_bytes[]
    """

    def __init__(self, shard_dir: str = path_canon.canonicalize("data/weights/shards"),
                  max_chunk_mb: int = 500, quantize: bool = False):
        self._dir = Path(shard_dir)
        self._max_chunk_mb = max_chunk_mb
        self._max_chunk_bytes = max_chunk_mb * 1024 * 1024
        # [P748 第1档] int8 量化落盘门控：True 时 float32/16 叶子按 absmax symmetric
        # 量化为 int8（算法对齐 checkpoint_quant_codec_mixin._quant_recursive：
        # q=clip(round(arr/amax*127),-127,127)int8，反量化 q.float32*amax/127）。
        # entry 自描述：dtype_str="q1:<orig_dtype>" + raw 前 8B f64 scale。
        # 旧 dtype_str="float32" 条目布局完全不变 → 旧分片零兼容风险。
        self._quantize = bool(quantize)
        self._dir.mkdir(parents=True, exist_ok=True)

    def shard(self, module_name: str,
               weights: Dict[str, np.ndarray],
               source_width: int = 0) -> ShardIndex:
        """将权重字典按500MB分片拆分

        Args:
            module_name: 模块名 (如 'vision', 'language', 'cognitive')
            weights: {param_name: np.ndarray}
            source_width: 源模型宽度 (用于元数据记录)

        Returns:
            ShardIndex 分片索引
        """
        mod_dir = self._dir / module_name
        mod_dir.mkdir(parents=True, exist_ok=True)

        # [P720-D1] 空权重守卫：禁止空 dict 覆写既有仓库 manifest（截断向量之一）
        if not weights:
            logger.warning("分片跳过: %s 权重为空，不动既有仓库", module_name)
            return ShardIndex(
                module_name=module_name, total_chunks=0, total_size_mb=0.0,
                created_at=time.strftime("%Y-%m-%dT%H:%M:%S"))

        # [P720-D1] 落盘规模衰减保护：新键数 < 旧键数 80% → 判异常部分装配轮，
        # 拒绝覆写主仓库 manifest，改写 .partial/ 侧目录（主仓库完整性保留）。
        _prev_keys = 0
        _main_manifest = mod_dir / "manifest.json"
        if _main_manifest.exists():
            try:
                with open(_main_manifest, "r") as _f:
                    _prev = ShardIndex.from_dict(json.load(_f))
                _prev_keys = sum(
                    int(c.shape[0]) if c.shape else 0 for c in _prev.chunks)
            except Exception as e:
                logger.warning("shard 执行失败: %s", e)
                _prev_keys = 0
        if _prev_keys and len(weights) < 0.8 * _prev_keys:
            logger.warning(
                "[P720] 落盘规模衰减保护: %s 新键数=%d < 旧键数=%.0f 的 80%% → "
                "拒绝覆写主仓库 manifest，改写 .partial/（主仓库保留）",
                module_name, len(weights), _prev_keys)
            mod_dir = mod_dir / ".partial"
            mod_dir.mkdir(parents=True, exist_ok=True)

        chunks: List[ChunkMeta] = []
        chunk_buf: Dict[str, np.ndarray] = {}
        chunk_bytes = 0
        chunk_id = 0

        for name, arr in sorted(weights.items()):
            arr_bytes = arr.nbytes
            if chunk_bytes + arr_bytes > self._max_chunk_bytes and chunk_buf:
                meta = self._write_chunk(mod_dir, chunk_id, chunk_buf)
                chunks.append(meta)
                chunk_buf = {}
                chunk_bytes = 0
                chunk_id += 1

            chunk_buf[name] = arr
            chunk_bytes += arr_bytes

        if chunk_buf:
            meta = self._write_chunk(mod_dir, chunk_id, chunk_buf)
            chunks.append(meta)

        total_mb = sum(c.size_bytes for c in chunks) / 1e6
        index = ShardIndex(
            module_name=module_name,
            total_chunks=len(chunks),
            total_size_mb=round(total_mb, 2),
            chunks=chunks,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            source_width=source_width,
            max_chunk_mb=self._max_chunk_mb,
        )

        # [P720-D1] manifest 原子写：先写 tmp 再 os.replace（杜绝写一半截断）
        _tmp_manifest = mod_dir / "manifest.json.tmp"
        with open(_tmp_manifest, "w", encoding="utf-8") as f:
            json.dump(index.to_dict(), f, indent=2, ensure_ascii=False)
        os.replace(str(_tmp_manifest), str(mod_dir / "manifest.json"))

        with open(mod_dir / "version.txt", "w") as f:
            f.write(str(int(time.time())))

        # [P720-D1] 旧 chunk 不删除：移入 .orphan/（不引用但可追溯）。
        # .partial/ 侧目录不动主仓库，不做孤儿迁移。
        if mod_dir.name != ".partial":
            _new_files = {c.file_name for c in chunks}
            _orphan_dir = mod_dir / ".orphan"
            _moved = []
            for _fpath in sorted(mod_dir.glob("chunk_*.nshard")):
                if _fpath.name not in _new_files:
                    _orphan_dir.mkdir(exist_ok=True)
                    os.replace(str(_fpath), str(_orphan_dir / _fpath.name))
                    _moved.append(_fpath.name)
            if _moved:
                logger.info("[P720] 旧分片移入 .orphan/: %d 个（样例 %s）",
                            len(_moved), _moved[:3])
            # [P1035 §31.3] 主仓库写成功后清理陈旧 .partial/：
            # 此前被 80% 衰减保护拒写主仓库而落入 .partial 的尝试，
            # 在主仓库更新成功后已无保留价值（读侧 _p690_merge_sidecar 显式 skip
            # .partial），残留只会误导排查为"写入中断"。
            _stale_partial = mod_dir / ".partial"
            if _stale_partial.is_dir():
                import shutil as _sh
                _partial_sz = sum(f.stat().st_size for f in _stale_partial.rglob("*") if f.is_file())
                _sh.rmtree(_stale_partial)
                logger.info("[P1035] 主仓库更新后清理陈旧 .partial/ (%d bytes)", _partial_sz)

        logger.info("分片完成: %s → %d chunks (%.1f MB)", module_name,
                      len(chunks), total_mb)
        return index

    def _write_chunk(self, mod_dir: Path, chunk_id: int,
                      buf: Dict[str, np.ndarray]) -> ChunkMeta:
        fname = f"chunk_{chunk_id:04d}.nshard"
        fpath = mod_dir / fname

        total_raw = 0
        entries = []
        for name, arr in sorted(buf.items()):
            # [P748 第1档] 量化叶子：float32/16 → int8 + scale（算法对齐 codec mixin）
            if (self._quantize and arr.dtype in (np.float32, np.float16)
                    and arr.size > 0):
                f32 = arr.astype(np.float32)
                amax = float(np.abs(f32).max()) or 1.0
                q = np.clip(np.round(f32 / amax * 127), -127, 127).astype(np.int8)
                entries.append((name, arr.shape, "q1:float32",
                                q.tobytes(), float(amax)))
                total_raw += len(q.tobytes())
            else:
                raw = arr.tobytes()
                entries.append((name, arr.shape, str(arr.dtype), raw, None))
                total_raw += len(raw)

        with open(fpath, "wb") as f:
            for name, shape, dtype_str, raw, scale in entries:
                ndim = len(shape)
                dtype_bytes = dtype_str.encode("utf-8")
                dtype_len = len(dtype_bytes)
                name_bytes = name.encode("utf-8")
                name_len = len(name_bytes)
                header = struct.pack(HEADER_FMT, MAGIC, VERSION,
                                      dtype_len, ndim, len(raw))
                f.write(header)
                f.write(struct.pack("<" + "I" * ndim, *shape))
                f.write(dtype_bytes)
                f.write(struct.pack("<I", name_len))
                f.write(name_bytes)
                if scale is not None:
                    f.write(struct.pack("<d", scale))
                f.write(raw)

        fhash = hashlib.sha256()
        with open(fpath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                fhash.update(chunk)

        return ChunkMeta(
            chunk_id=chunk_id,
            file_name=fname,
            size_bytes=total_raw,
            shape=(len(entries),),
            dtype="mixed",
            hash=fhash.hexdigest()[:16],
            name=",".join(n for n, _, _, _, _ in entries[:5]),
        )

    def _iter_chunk_names(self, fpath: Path):
        """只扫 header，逐个 yield 参数名，不解数据体（P720 流式读侧）。"""
        with open(fpath, "rb") as f:
            while True:
                header = f.read(struct.calcsize(HEADER_FMT))
                if not header or len(header) < struct.calcsize(HEADER_FMT):
                    break
                magic, ver, dtype_len, ndim, data_len = struct.unpack(
                    HEADER_FMT, header)
                if magic != MAGIC or ver != VERSION:
                    break
                f.read(4 * ndim)                       # shape
                dtype_str = f.read(dtype_len).decode("utf-8")
                name_len = struct.unpack("<I", f.read(4))[0]
                name = f.read(name_len).decode("utf-8")
                skip = data_len + (8 if dtype_str.startswith("q1:") else 0)
                f.seek(skip, 1)
                yield name

    def list_keys(self, module_name: str) -> Dict[str, int]:
        """[P720] 只扫 header 不解数据，返回 key → chunk_id（同键先到先得）。

        用途：读侧流式加载前先建"键 → 分片"索引，避免全量反量化驻留。
        内存开销与权重体积无关，只与键名长度相关。
        """
        manifest_path = self._dir / module_name / "manifest.json"
        if not manifest_path.exists():
            return {}
        with open(manifest_path, "r") as f:
            index = ShardIndex.from_dict(json.load(f))

        out: Dict[str, int] = {}
        for chunk in index.chunks:
            fpath = self._dir / module_name / chunk.file_name
            if not fpath.exists():
                continue
            try:
                for name in self._iter_chunk_names(fpath):
                    if name not in out:
                        out[name] = chunk.chunk_id
            except Exception as e:  # noqa: BLE001 — 单分片坏不拖死整索引
                logger.warning("list_keys 执行失败: %s", e)
                continue
        return out

    def load_chunk(self, module_name: str, chunk_id: int,
                   only_names: Optional[Set[str]] = None
                   ) -> Dict[str, np.ndarray]:
        """按需加载单个分片，还原原始参数名。

        [P720 2026-11-09] 新增 only_names：仅反量化/复制命中键，其余
        seek 跳过。默认 None = 原全量语义（零行为变化）。读侧全量 2399 键
        反量化后 4.04GB 常驻是启动期跌破内存红线的头号原因（实测 14:32:18
        avail=6.68GB → 14:39:40 free=0.62GB，14:51–14:58 回升 4.0GB 即该批
        释放），过滤后只保留真实命中的 174 键。
        """
        mod_dir = self._dir / module_name
        fname = f"chunk_{chunk_id:04d}.nshard"
        fpath = mod_dir / fname
        if not fpath.exists():
            logger.warning("分片不存在: %s", fpath)
            return {}

        result = {}
        with open(fpath, "rb") as f:
            while True:
                header = f.read(struct.calcsize(HEADER_FMT))
                if not header or len(header) < struct.calcsize(HEADER_FMT):
                    break
                magic, ver, dtype_len, ndim, data_len = struct.unpack(
                    HEADER_FMT, header)
                if magic != MAGIC or ver != VERSION:
                    break

                shape = struct.unpack("<" + "I" * ndim,
                                       f.read(4 * ndim))
                dtype_str = f.read(dtype_len).decode("utf-8")
                # 读取参数名 (data_len 之前有一个 name_len 字段)
                name_len_bytes = f.read(4)
                name_len = struct.unpack("<I", name_len_bytes)[0]
                name = f.read(name_len).decode("utf-8")
                # [P720] q1 条目在 raw 前多 8B f64 scale；跳过时要一并算入
                body = data_len + (8 if dtype_str.startswith("q1:") else 0)
                if only_names is not None and name not in only_names:
                    f.seek(body, 1)
                    continue
                # [P748 第1档] q1:<orig_dtype> = int8 量化条目：raw 前 8B f64 scale
                if dtype_str.startswith("q1:"):
                    scale = struct.unpack("<d", f.read(8))[0]
                    raw = f.read(data_len)
                    arr = np.frombuffer(raw, dtype=np.int8).astype(
                        np.float32).copy() * (scale / 127.0)
                else:
                    raw = f.read(data_len)
                    arr = np.frombuffer(raw, dtype=np.dtype(dtype_str)).copy()
                # [2026-10-10 P585] 0维标量（ndim=0）shape 为空 tuple，原 shape[0] 越界崩
                # （实证：存量 language_bridge.pt 含标量参数，分片写入成功但读取 IndexError）
                if len(shape) == 0:
                    arr = arr.reshape(())
                elif len(shape) > 1 or shape[0] != arr.size:
                    arr = arr.reshape(shape)
                result[name] = arr

        return result

    def load_module(self, module_name: str) -> Dict[str, np.ndarray]:
        """加载整个模块的所有分片"""
        manifest_path = self._dir / module_name / "manifest.json"
        if not manifest_path.exists():
            return {}
        with open(manifest_path, "r") as f:
            index = ShardIndex.from_dict(json.load(f))

        result = {}
        for chunk in index.chunks:
            result.update(self.load_chunk(module_name, chunk.chunk_id))
        return result

    def verify(self, module_name: str) -> Tuple[bool, str]:
        """校验所有分片的完整性"""
        manifest_path = self._dir / module_name / "manifest.json"
        if not manifest_path.exists():
            return False, "manifest not found"

        with open(manifest_path, "r") as f:
            index = ShardIndex.from_dict(json.load(f))

        for chunk in index.chunks:
            fpath = self._dir / module_name / chunk.file_name
            if not fpath.exists():
                return False, f"chunk {chunk.chunk_id} missing"

            fhash = hashlib.sha256()
            with open(fpath, "rb") as f:
                for block in iter(lambda: f.read(65536), b""):
                    fhash.update(block)
            actual_hash = fhash.hexdigest()[:16]
            if actual_hash != chunk.hash:
                return False, (
                    f"chunk {chunk.chunk_id} hash mismatch: "
                    f"expected {chunk.hash}, got {actual_hash}")

        return True, f"all {len(index.chunks)} chunks verified"

    def list_modules(self) -> List[str]:
        """列出所有已分片的模块"""
        modules = []
        if self._dir.exists():
            for d in self._dir.iterdir():
                if d.is_dir() and (d / "manifest.json").exists():
                    modules.append(d.name)
        return sorted(modules)

    def get_index(self, module_name: str) -> Optional[ShardIndex]:
        """获取模块的分片索引"""
        manifest_path = self._dir / module_name / "manifest.json"
        if not manifest_path.exists():
            return None
        with open(manifest_path, "r") as f:
            return ShardIndex.from_dict(json.load(f))

    def delete_module(self, module_name: str):
        """删除模块的所有分片"""
        mod_dir = self._dir / module_name
        if mod_dir.exists():
            import shutil
            shutil.rmtree(mod_dir)
            logger.info("分片已删除: %s", module_name)

    def save_dir(self, directory: str, max_chunk_mb: Optional[int] = None):
        """批量分片目录下所有 .npy/.npz 文件

        合并自 ShardedWeightStore.save_dir — 消除重复实现
        """
        import numpy as np
        d = Path(directory)
        if not d.exists():
            logger.warning("目录不存在: %s", d)
            return
        limit = max_chunk_mb or self._max_chunk_mb
        for f in sorted(d.glob("*.npy")):
            arr = np.load(str(f))
            if arr.nbytes > limit * 1024 * 1024:
                self.shard(f.stem, {f.name: arr})
        for f in sorted(d.glob("*.npz")):
            data = dict(np.load(str(f)))
            self.shard(f.stem, data)

