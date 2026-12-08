# -*- coding: utf-8 -*-
"""参数提纯流水线 — 分片→剪枝→量化→压缩 四阶段闭环

闭环:
  实时学习 → weights/primary/ (全精度多分片)
       ↓
  后台精炼 (夜间任务/空闲触发)
       ↓
  weights/refined/ (剪枝FP16+压缩 ~200MB)
       ↓
  下次启动加载精炼版本 → 推理/训练更快

四阶段:
  Stage 0: SCAN    扫描 primary/ 目录, 统计文件数与大小
  Stage 1: SHARD   若未分片 → 按500MB分片
  Stage 2: PRUNE   剪枝去冗余 (阈值+百分位)
  Stage 3: QUANT   量化 FP32→FP16/INT8
  Stage 4: COMPRESS gzip压缩保存 + 版本记录

触发策略 (5种):
  cron       — 定时 (如每天凌晨2点)
  idle       — 系统空闲 (CPU<10%, GPU<30%)
  backlog    — 未精炼文件积压 >10
  shutdown   — 关闭时自动精炼
  incremental — 仅精炼变更的文件 (SHA256 diff)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import gzip
import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .shard import WeightSharder, ShardIndex
from common.L1_0_definitions.types.infra.refine_pipeline_types import (
    RefineConfig,
    RefineReport,
)

logger = logging.getLogger("RefinePipeline")


class RefinePipeline(BaseModule):
    """参数提纯流水线编排器

    用法:
      pipeline = RefinePipeline(RefineConfig())
      report = pipeline.run(project_root=".")
      pipeline.load_refined("vision")  # 按模块加载精炼权重
    """

    def __init__(self, config: RefineConfig = None, project_root: str = "."):
        self.config = config or RefineConfig()
        self.root = Path(project_root)
        self.sharder = WeightSharder(
            str(self.root / self.config.shard_dir),
            max_chunk_mb=self.config.max_chunk_mb)

    # ── [2026-10-08 下沉恢复] 阶段0.5: 远端产出归集（RemoteIngest） ──

    def ingest(self, name: str, data: Any, normalize: str = "zscore",
               overwrite: bool = True) -> Dict[str, Any]:
        """远端异构产出 → 归一化/清洗 → .npy 写主线 primary 目录 → 进入精炼。

        复用 RemoteIngest（跨设备算力池数据回流段），写入后由 scan/shard/
        prune/quant/compress 既有四阶段接管（不重造）。

        Args:
            name: 数据键名（如 "remote_sense_embed"、"user_style_shift"）
            data: 异构输入（ndarray/list/dict/bytes）
            normalize: "zscore"|"minmax"|"none"
            overwrite: 同名已存在是否覆盖

        Returns:
            {"ok", "name", "path", "shape", "mode"}；失败返回 {"ok": False, "error"}。
        """
        try:
            from common.L4_0_engines.infra.refine.remote_ingest import RemoteIngest
            ri = RemoteIngest(
                primary_dir=str(self.root / self.config.primary_dirs[0]),
                project_root=str(self.root))
            return ri.ingest(name, data, normalize=normalize, overwrite=overwrite)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("远端归集触发失败(降级): %s", str(e)[:120])
            return {"ok": False, "error": str(e)[:200]}

    # ── 阶段0: 扫描 ──

    def scan(self) -> Dict[str, Any]:
        scanned: Dict[str, str] = {}
        total_bytes = 0
        for src in self.config.primary_dirs:
            src_path = self.root / src
            if not src_path.exists():
                continue
            for fpath in sorted(src_path.rglob("*.npy")):
                if "refined" in str(fpath):
                    continue
                name = fpath.stem
                if name.endswith("_meta") or name.startswith("."):
                    continue
                rel = str(fpath.relative_to(self.root))
                scanned[name] = rel
                total_bytes += fpath.stat().st_size
        return {
            "files": len(scanned),
            "total_mb": round(total_bytes / 1e6, 2),
            "paths": scanned,
        }

    # ── 阶段1: 分片 ──

    def shard(self, module_name: str,
               weights: Dict[str, np.ndarray]) -> ShardIndex:
        return self.sharder.shard(module_name, weights)

    # ── 阶段2: 剪枝 ──

    def prune(self, weights: Dict[str, np.ndarray]) -> dict:
        pruned = {}
        stats = {}
        before_total = 0
        after_total = 0

        for name, arr in weights.items():
            before_bytes = arr.nbytes
            if arr.dtype not in (np.float32, np.float64):
                pruned[name] = arr
                stats[name] = {"kept": 1.0}
                before_total += before_bytes
                after_total += before_bytes
                continue

            abs_arr = np.abs(arr.astype(np.float32))
            dyn = np.percentile(abs_arr, self.config.prune_percentile) if arr.size > 10 else 0.0
            effective = max(self.config.prune_threshold, dyn * 0.5)
            mask = abs_arr >= effective
            pruned_arr = (arr.astype(np.float32) * mask).astype(arr.dtype)
            kept = float(np.count_nonzero(pruned_arr)) / max(np.count_nonzero(arr), 1)

            pruned[name] = pruned_arr
            stats[name] = {"kept": round(kept, 3)}
            before_total += before_bytes
            after_total += pruned_arr.nbytes

        reduction = round((1 - after_total / max(before_total, 1)) * 100, 1)
        return {
            "phase": "prune",
            "before_mb": round(before_total / 1e6, 2),
            "after_mb": round(after_total / 1e6, 2),
            "reduction_pct": reduction,
            "weights": pruned,
        }

    # ── 阶段3: 量化 ──

    def quantize(self, weights: Dict[str, np.ndarray]) -> dict:
        quantized = {}
        before_total = 0
        after_total = 0
        dtype_map = {16: np.float16, 8: np.int8}

        for name, arr in weights.items():
            before_total += arr.nbytes
            if arr.dtype in (np.float16, np.int8, np.int16):
                quantized[name] = arr
                after_total += arr.nbytes
                continue

            target = dtype_map.get(self.config.quant_bits, np.float16)
            if target == np.int8:
                amin, amax = float(arr.min()), float(arr.max())
                scale = (amax - amin) / 255.0 if amax > amin else 1.0
                arr_q = ((arr - amin) / max(scale, 1e-8)).round().clip(0, 255).astype(np.int8)
                quantized[f"{name}_scale"] = np.array([amin, scale], dtype=np.float32)
                after_total += arr_q.nbytes + 8
            else:
                arr_q = arr.astype(target)
                after_total += arr_q.nbytes

            quantized[name] = arr_q

        reduction = round((1 - after_total / max(before_total, 1)) * 100, 1)
        return {
            "phase": "quantize",
            "bits": self.config.quant_bits,
            "before_mb": round(before_total / 1e6, 2),
            "after_mb": round(after_total / 1e6, 2),
            "reduction_pct": reduction,
            "weights": quantized,
        }

    # ── 阶段4: 压缩保存 ──

    def compress(self, weights: Dict[str, np.ndarray]) -> dict:
        out = self.root / self.config.refined_dir
        out.mkdir(parents=True, exist_ok=True)

        manifest = {}
        total_raw = 0
        total_cmp = 0

        for name, arr in sorted(weights.items()):
            safe_name = name.replace("/", "_").replace("\\", "_")
            raw = arr.tobytes()
            compressed = gzip.compress(raw, compresslevel=self.config.compress_level)

            fname = f"{safe_name}.wnpz"
            fpath = out / fname
            with open(fpath, "wb") as f:
                f.write(struct.pack("<I", 1))
                f.write(struct.pack("<I", arr.ndim))
                for d in arr.shape:
                    f.write(struct.pack("<I", d))
                dtype_bytes = str(arr.dtype).encode("utf-8")
                f.write(struct.pack("<I", len(dtype_bytes)))
                f.write(dtype_bytes)
                f.write(struct.pack("<Q", len(compressed)))
                f.write(compressed)

            h = hashlib.sha256(compressed).hexdigest()[:12]
            manifest[name] = {
                "file": fname,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "raw_bytes": len(raw),
                "compressed_bytes": len(compressed),
                "ratio": round(len(compressed) / max(len(raw), 1), 3),
                "hash": h,
            }
            total_raw += len(raw)
            total_cmp += len(compressed)

        with open(out / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        reduction = round((1 - total_cmp / max(total_raw, 1)) * 100, 1)
        return {
            "phase": "compress",
            "raw_mb": round(total_raw / 1e6, 2),
            "compressed_mb": round(total_cmp / 1e6, 2),
            "reduction_pct": reduction,
            "files": len(manifest),
        }

    # ── 总流水线 ──

    def run(self, direct_weights: Dict[str, np.ndarray] = None
             ) -> RefineReport:
        t0 = time.time()
        report = RefineReport(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))

        if direct_weights:
            weights = direct_weights
            source_mb = sum(a.nbytes for a in weights.values()) / 1e6
            report.source_files = len(weights)
            report.source_size_mb = round(source_mb, 2)
        else:
            scan_result = self.scan()
            report.source_files = scan_result["files"]
            report.source_size_mb = scan_result["total_mb"]
            if not scan_result["files"]:
                report.status = "skip"
                report.elapsed_s = round(time.time() - t0, 2)
                return report

            weights = {}
            for name, rel in scan_result["paths"].items():
                try:
                    weights[name] = np.load(str(self.root / rel))
                except Exception as e:
                    logger.debug("run 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("refine").debug('skip: %s', traceback.format_exc()[-120:])
        # 分片 (仅当未分片)
        try:
            self.sharder.shard("primary", weights)
        except Exception as e:
            logger.debug("run 执行失败: %s", e)
            import traceback; import logging
            get_logger("refine").debug('skip: %s', traceback.format_exc()[-120:])
        # 剪枝
        prune_result = self.prune(weights)
        report.phases.append({k: v for k, v in prune_result.items()
                               if k != "weights"})

        # 量化
        quant_result = self.quantize(prune_result["weights"])
        report.phases.append({k: v for k, v in quant_result.items()
                               if k != "weights"})

        # 压缩保存
        compress_result = self.compress(quant_result["weights"])
        report.phases.append(compress_result)

        report.refined_size_mb = compress_result["compressed_mb"]
        report.reduction_pct = round(
            (1 - report.refined_size_mb / max(report.source_size_mb, 0.001)) * 100, 1)
        report.status = "ok"
        report.elapsed_s = round(time.time() - t0, 2)

        # 版本记录
        self._save_version(report)

        logger.info("精炼完成: %.1f→%.1fMB (-%.1f%%), %.2fs",
                     report.source_size_mb, report.refined_size_mb,
                     report.reduction_pct, report.elapsed_s)
        return report

    def _save_version(self, report: RefineReport):
        vpath = self.root / self.config.refined_dir / "version.json"
        vpath.parent.mkdir(parents=True, exist_ok=True)
        version = {
            "refined_at": time.time(),
            "refined_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_files": report.source_files,
            "source_size_mb": report.source_size_mb,
            "refined_size_mb": report.refined_size_mb,
            "reduction_pct": report.reduction_pct,
            "pipeline": f"prune_{self.config.prune_threshold}_"
                        f"quant_{self.config.quant_bits}",
            "status": report.status,
        }
        with open(vpath, "w", encoding="utf-8") as f:
            json.dump(version, f, indent=2)

    def load_refined(self, module_name: str = None,
                      names: List[str] = None) -> Dict[str, np.ndarray]:
        """加载精炼权重"""
        out = self.root / self.config.refined_dir
        mp = out / "manifest.json"
        if not mp.exists():
            return {}

        with open(mp, "r") as f:
            manifest = json.load(f)

        loaded = {}
        for key in (names or list(manifest.keys())):
            entry = manifest.get(key)
            if entry is None:
                continue
            fpath = out / entry["file"]
            if not fpath.exists():
                continue
            try:
                with open(fpath, "rb") as f:
                    ver = struct.unpack("<I", f.read(4))[0]
                    ndim = struct.unpack("<I", f.read(4))[0]
                    shape = tuple(struct.unpack("<" + "I" * ndim, f.read(4 * ndim)))
                    dt_len = struct.unpack("<I", f.read(4))[0]
                    dtype = f.read(dt_len).decode("utf-8")
                    comp_len = struct.unpack("<Q", f.read(8))[0]
                    compressed = f.read(comp_len)
                raw = gzip.decompress(compressed)
                arr = np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape)
                loaded[key] = arr
            except Exception as e:
                logger.debug("load_refined 执行失败: %s", e)
                import traceback; import logging
                get_logger("refine").debug('skip: %s', traceback.format_exc()[-120:])
        return loaded

    def has_refined(self) -> bool:
        mp = self.root / self.config.refined_dir / "manifest.json"
        return mp.exists()
