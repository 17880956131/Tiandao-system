# -*- coding: utf-8 -*-
"""WeightRefinery 核心精炼逻辑

职责:
  - 剪枝 (prune_weights)
  - 量化 (quantize_weights)
  - 压缩/保存 (save_refined)
  - run_refinery 主管道
  - incremental_refine 增量精炼
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR
from common.L2_0_tools.training.weight.refinery.types import RefineConfig, scan_raw_weights

logger = logging.getLogger("WeightRefinery")

_SNAPSHOT_CACHE: Dict[str, Tuple[float, str]] = {}


# ==========================================================================
# 压缩基础
# ==========================================================================

def _compress_array(arr: np.ndarray, level: int = 6) -> bytes:
    return gzip.compress(arr.tobytes(), compresslevel=level)


def _decompress_array(data: bytes, shape: tuple, dtype: str) -> np.ndarray:
    arr = np.frombuffer(gzip.decompress(data), dtype=np.dtype(dtype))
    return arr.reshape(shape)


# ==========================================================================
# 阶段二: 剪枝
# ==========================================================================

def _prune_array(arr: np.ndarray, threshold: float,
                  percentile: float) -> Tuple[np.ndarray, float]:
    if arr.size == 0:
        return arr, 0.0

    orig_nnz = int(np.count_nonzero(arr))

    abs_arr = np.abs(arr)
    dyn_threshold = np.percentile(abs_arr, percentile) if arr.size > 10 else 0.0
    effective = max(threshold, dyn_threshold * 0.5)

    mask = abs_arr >= effective
    pruned = arr * mask

    new_nnz = int(np.count_nonzero(pruned))
    kept = new_nnz / max(orig_nnz, 1)

    return pruned.astype(arr.dtype), kept


def prune_weights(weights: Dict[str, np.ndarray],
                   threshold: float = 0.005,
                   percentile: float = 5.0) -> Tuple[Dict[str, np.ndarray], dict]:
    pruned = {}
    stats = {}
    total_before = 0
    total_after = 0

    for name, arr in weights.items():
        if arr.dtype not in (np.float32, np.float16, np.float64):
            pruned[name] = arr
            stats[name] = {"kept": 1.0, "dtype": str(arr.dtype)}
            continue

        before_bytes = arr.nbytes
        pruned_arr, kept = _prune_array(arr.astype(np.float32),
                                         threshold, percentile)
        after_bytes = pruned_arr.nbytes

        pruned[name] = pruned_arr
        stats[name] = {"kept": round(kept, 3), "dtype": str(pruned_arr.dtype),
                        "before_mb": round(before_bytes / 1e6, 2),
                        "after_mb": round(after_bytes / 1e6, 2)}
        total_before += before_bytes
        total_after += after_bytes

    return pruned, {
        "phase": "prune",
        "total_before_mb": round(total_before / 1e6, 2),
        "total_after_mb": round(total_after / 1e6, 2),
        "reduction_pct": round((1 - total_after / max(total_before, 1)) * 100, 1),
        "per_file": stats,
    }


# ==========================================================================
# 阶段三: 量化
# ==========================================================================

def quantize_weights(weights: Dict[str, np.ndarray],
                      bits: int = 16) -> Tuple[Dict[str, np.ndarray], dict]:
    quantized = {}
    stats = {}
    total_before = 0
    total_after = 0

    dtype_map = {16: np.float16, 8: np.int8}

    for name, arr in weights.items():
        before_bytes = arr.nbytes
        if arr.dtype in (np.float16, np.int8, np.int16):
            quantized[name] = arr
            stats[name] = {"dtype": str(arr.dtype), "quantized": False}
            total_before += before_bytes
            total_after += before_bytes
            continue

        target_dtype = dtype_map.get(bits, np.float16)

        if target_dtype == np.int8:
            amin, amax = float(arr.min()), float(arr.max())
            scale = (amax - amin) / 255.0 if amax > amin else 1.0
            arr_q = ((arr - amin) / max(scale, 1e-8)).round().clip(0, 255).astype(np.int8)
            quantized[name + "_scale"] = np.array([amin, scale], dtype=np.float32)
        else:
            arr_q = arr.astype(target_dtype)

        after_bytes = arr_q.nbytes
        quantized[name] = arr_q
        stats[name] = {"dtype": str(target_dtype), "quantized": True,
                        "before_mb": round(before_bytes / 1e6, 2),
                        "after_mb": round(after_bytes / 1e6, 2)}
        total_before += before_bytes
        total_after += after_bytes

    return quantized, {
        "phase": "quantize",
        "bits": bits,
        "total_before_mb": round(total_before / 1e6, 2),
        "total_after_mb": round(total_after / 1e6, 2),
        "reduction_pct": round((1 - total_after / max(total_before, 1)) * 100, 1),
        "per_file": stats,
    }


# ==========================================================================
# 阶段四: 压缩保存
# ==========================================================================

def save_refined(weights: Dict[str, np.ndarray],
                  output_dir: str, project_root: str = ".",
                  compress_level: int = 6) -> dict:
    """归一化目录: refined/core/{core_ver}/"""
    try:
        from common.L2_0_tools.modeling.weights.core.store import (
            refined_core_dir, CoreWeightManifest, save_core_manifest,
            get_core_model_version, save_plugin_manifest,
            PluginWeightManifest)
        core_ver = get_core_model_version(project_root)
        out = refined_core_dir(project_root, create=True)
        sig_dir = str(out)
        is_core = True
    except Exception:
        out_raw = Path(project_root) / output_dir
        out_raw.mkdir(parents=True, exist_ok=True)
        out = out_raw
        sig_dir = str(out)
        is_core = False

    out.mkdir(parents=True, exist_ok=True)

    index = {}
    total_raw = 0
    total_compressed = 0

    for name, arr in weights.items():
        key = name.replace("/", "_").replace("\\", "_")
        compressed = _compress_array(arr, compress_level)

        fname = "%s.wnpz" % key
        fpath = out / fname

        header = struct.pack("<IIQQ",
                              1,
                              arr.ndim,
                              arr.nbytes,
                              len(compressed))
        with open(fpath, "wb") as f:
            f.write(header)
            f.write(b"SHAPE")
            f.write(struct.pack("<I", arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<I", d))
            f.write(b"TYPE")
            dtype_str = str(arr.dtype).encode("utf-8")
            f.write(struct.pack("<I", len(dtype_str)))
            f.write(dtype_str)
            f.write(b"DATA")
            f.write(compressed)

        fhash = hashlib.sha256(compressed).hexdigest()[:12]
        index[key] = {
            "file": fname,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "raw_bytes": arr.nbytes,
            "compressed_bytes": len(compressed),
            "ratio": round(len(compressed) / max(arr.nbytes, 1), 3),
            "hash": fhash,
        }
        total_raw += arr.nbytes
        total_compressed += len(compressed)

    index_path = out / "manifest.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    try:
        if is_core:
            manifest = CoreWeightManifest(
                core_model_ver=core_ver,
                weight_files=index,
                total_size_mb=round(total_compressed / 1e6, 2),
            )
            save_core_manifest(manifest, out)
        else:
            from common.L2_0_tools.pipeline_version import (
                bind_pipeline_to_weights)
            bind_pipeline_to_weights(
                output_dir, weight_files=index,
                project_root=project_root,
                notes="save_refined 自动绑定")
    except Exception:
        import traceback
        get_logger().debug('skip: %s', traceback.format_exc()[-120:])

    return {
        "phase": "compress_save",
        "total_raw_mb": round(total_raw / 1e6, 3) if total_raw > 0 else 0,
        "total_compressed_mb": round(total_compressed / 1e6, 3) if total_compressed > 0 else 0,
        "reduction_pct": round(
            (1 - total_compressed / max(total_raw, 1)) * 100, 1),
        "files": len(index),
        "output_dir": str(out),
        "sig_dir": sig_dir,
    }


# ==========================================================================
# 总管道: scan → prune → quantize → compress
# ==========================================================================

def run_refinery(config, project_root: str = ".") -> dict:
    """权重精炼主管道: 扫描 → 剪枝 → 量化 → 压缩保存"""

    config = config or RefineConfig()

    report = {
        "timestamp": time.time(),
        "config": {
            "prune_threshold": config.prune_threshold,
            "prune_percentile": config.prune_percentile,
            "quant_bits": config.quant_bits,
        },
        "phases": [],
    }

    # 阶段0: 扫描
    t0 = time.time()
    scanned = scan_raw_weights(config.source_dirs, project_root)
    if not scanned:
        report["status"] = "skip"
        report["message"] = "无原始权重文件"
        return report

    loaded_weights = {}
    root = Path(project_root)
    for name, rel in scanned.items():
        fpath = root / rel
        try:
            arr = np.load(fpath)
            loaded_weights[name] = arr
        except Exception as e:
            logger.debug("跳过 %s: %s", name, str(e)[:60])

    scan_size = sum(a.nbytes for a in loaded_weights.values())
    report["scan"] = {"files": len(loaded_weights),
                       "total_mb": round(scan_size / 1e6, 2),
                       "elapsed_s": round(time.time() - t0, 2)}
    logger.info("扫描完成: %d 文件, %.1f MB",
                 len(loaded_weights), scan_size / 1e6)

    # 阶段1: 剪枝
    t1 = time.time()
    pruned, prune_rpt = prune_weights(
        loaded_weights, config.prune_threshold, config.prune_percentile)
    prune_rpt["elapsed_s"] = round(time.time() - t1, 2)
    report["phases"].append(prune_rpt)
    logger.info("剪枝完成: %.1f→%.1f MB (-%.1f%%)",
                 prune_rpt["total_before_mb"], prune_rpt["total_after_mb"],
                 prune_rpt["reduction_pct"])

    # 阶段2: 量化
    t2 = time.time()
    quantized, quant_rpt = quantize_weights(pruned, config.quant_bits)
    quant_rpt["elapsed_s"] = round(time.time() - t2, 2)
    report["phases"].append(quant_rpt)
    logger.info("量化完成: %.1f→%.1f MB (-%.1f%%)",
                 quant_rpt["total_before_mb"], quant_rpt["total_after_mb"],
                 quant_rpt["reduction_pct"])

    # 阶段3: 压缩保存
    t3 = time.time()
    save_rpt = save_refined(
        quantized, config.output_dir, project_root, config.zstd_level)
    save_rpt["elapsed_s"] = round(time.time() - t3, 2)
    report["phases"].append(save_rpt)
    logger.info("压缩完成: %.1f→%.1f MB (-%.1f%%)",
                 save_rpt["total_raw_mb"], save_rpt["total_compressed_mb"],
                 save_rpt["reduction_pct"])

    # 版本记录
    version = {
        "refined_at": time.time(),
        "refined_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S",
                                         time.localtime()),
        "source_files": len(loaded_weights),
        "source_size_mb": round(scan_size / 1e6, 2),
        "refined_size_mb": save_rpt["total_compressed_mb"],
        "reduction_total_pct": round(
            (1 - save_rpt["total_compressed_mb"] / max(
                scan_size / 1e6, 0.001)) * 100, 1),
        "pipeline": "prune_%.3f+quant_%d+gzip_%d" % (
            config.prune_threshold, config.quant_bits,
            config.zstd_level),
    }
    vpath = Path(project_root) / config.version_file
    vpath.parent.mkdir(parents=True, exist_ok=True)
    with open(vpath, "w", encoding="utf-8") as f:
        json.dump(version, f, indent=2)

    report["version"] = version
    report["status"] = "ok"
    report["total_elapsed_s"] = round(time.time() - t0, 2)

    # 绑定 pipeline 指纹到权重 (v1.9.2)
    try:
        from common.L2_0_tools.pipeline_version import bind_pipeline_to_weights
        bind_pipeline_to_weights(
            config.output_dir,
            weight_files=save_rpt,
            project_root=project_root,
            notes="精炼时自动绑定")
    except Exception as e:
        logger.debug("pipeline指纹绑定失败: %s", str(e)[:60])

    summary = version["reduction_total_pct"]
    logger.info("精炼完成: %.1f→%.1f MB (-%.1f%%), 耗时 %.1fs",
                 version["source_size_mb"],
                 version["refined_size_mb"],
                 summary,
                 report["total_elapsed_s"])

    return report


# ==========================================================================
# 增量精炼
# ==========================================================================

def _compute_file_hash(fpath: Path) -> str:
    h = hashlib.sha256()
    with open(fpath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def incremental_refine(config, project_root: str = ".") -> dict:
    """增量精炼: 仅处理变化的文件"""

    config = config or RefineConfig()
    scanned = scan_raw_weights(config.source_dirs, project_root)
    root = Path(project_root)

    changed = {}
    unchanged = []
    total_scanned = 0

    for name, rel in scanned.items():
        fpath = root / rel
        total_scanned += 1
        try:
            mtime = fpath.stat().st_mtime
            fhash = _compute_file_hash(fpath)
            cache_key = str(fpath)
            prev = _SNAPSHOT_CACHE.get(cache_key)
            if prev and prev[1] == fhash and abs(prev[0] - mtime) < 1:
                unchanged.append(name)
                continue
            _SNAPSHOT_CACHE[cache_key] = (mtime, fhash)
            changed[name] = rel
        except Exception:
            changed[name] = rel

    report = {
        "status": "skip",
        "message": "",
        "scanned": total_scanned,
        "changed": len(changed),
        "unchanged": len(unchanged),
    }

    if not changed:
        report["message"] = "无变化，跳过精炼"
        report["unchanged_names"] = unchanged[:10]
        logger.info("增量精炼: %d/%d 文件变更，跳过精炼",
                     0, total_scanned)
        return report

    if len(unchanged) > 0 and len(changed) < total_scanned:
        logger.info("增量精炼: %d/%d 文件变更，仅精炼变化部分",
                      len(changed), total_scanned)

    loaded_weights = {}
    for name, rel in changed.items():
        try:
            arr = np.load(root / rel)
            loaded_weights[name] = arr
        except Exception as e:
            logger.debug("跳过 %s: %s", name, str(e)[:60])

    if not loaded_weights:
        report["message"] = "变化的文件均无法加载"
        return report

    t0 = time.time()
    pruned, prune_rpt = prune_weights(
        loaded_weights, config.prune_threshold, config.prune_percentile)
    quantized, quant_rpt = quantize_weights(pruned, config.quant_bits)

    existing_manifest = {}
    mp = root / config.output_dir / "manifest.json"
    if mp.exists():
        with open(mp, "r") as f:
            existing_manifest = json.load(f)

    save_rpt = save_refined(
        quantized, config.output_dir, project_root, config.zstd_level)

    elapsed = time.time() - t0
    report["status"] = "ok"
    report["elapsed_s"] = round(elapsed, 2)
    report["prune"] = prune_rpt
    report["quantize"] = quant_rpt
    report["compress"] = save_rpt
    logger.info("增量精炼完成: %d文件, %.1fs", len(changed), elapsed)
    return report
