# -*- coding: utf-8 -*-
"""
CleansingScanner — 天洁子系统核心模块

[2026-07-31 阶段6] 架构-品牌分离:
  SplitFile/TianJieReport/WeightFile 从品牌层动态加载,
  不硬编码 systems.tianjie。

天洗(WeightCleaner): 外部权重文件清洗为统一格式
天灾(FileSplitter):   外部大文件拆分

配置来源: configs/common/desktop/cleansing.yaml（经 P327 路由名 "cleansing" 解析）
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.brand import get_c4_brand_path
from common.L3_0_base.base.data_processor import BaseDataProcessor
_logger = logging.getLogger(__name__)


def _load_tianjie_scan_data():
    """[阶段6] 动态加载天劫扫描数据类型"""
    path = get_c4_brand_path("CleansingScanner")
    if not path:
        _logger = logging.getLogger("TianJie")
        _logger.warning("CleansingScanner brand_path 未配置")
        return None, None, None
    try:
        mod = importlib.import_module(f"{path}.scan_data")
        return (
            getattr(mod, "SplitFile", None),
            getattr(mod, "TianJieReport", None),
            getattr(mod, "WeightFile", None),
        )
    except ImportError as e:
        _logger.debug("_load_tianjie_scan_data 执行失败: %s", e)
        _logger = logging.getLogger("TianJie")
        _logger.warning("CleansingScanner scan_data not available at %s", path)
        return None, None, None


SplitFile, TianJieReport, WeightFile = _load_tianjie_scan_data()



class CleansingScanner(BaseDataProcessor):
    _tiandao_meta = {
        "name": "cleansing_scanner",
        "brain_region": "cerebellar_cleaner",
        "brain_function": "小脑清洁区 — 权重扫描与数据集清洁优化",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "scan",
        "description": "权重扫描与数据集清洁",
    }
    _instances: Dict[str, "CleansingScanner"] = {}
    _lock: threading.Lock = threading.Lock()

    FORMAT_HANDLERS = {
        ".npy": "_extract_numpy",
        ".pt": "_extract_torch",
        ".pth": "_extract_torch",
        ".safetensors": "_extract_safetensors",
        ".npz": "_extract_numpy",
    }

    def __init__(self, config_path: Optional[str] = None):
        super().__init__("tian_jie_scanner")
        # P327: 显式按 basename 走配置路由加载 cleansing.yaml（已迁移到 configs/desktop/），
        # 修正基类默认名 tian_jie_scanner.yaml 与真实文件不符导致配置从未加载的问题。
        if config_path:
            self._config = self._load_config(config_path)
        else:
            self._init_config("cleansing.yaml")
        # cleansing.yaml 顶层键为 tian_jie（兼容旧键 cleansing）
        section = self._config.get("tian_jie") or self._config.get("cleansing") or {}
        if not isinstance(section, dict):
            section = {}
        if section.get("thresholds"):
            self._config.setdefault("thresholds", section.get("thresholds"))
        self._registered_weights: Dict[str, WeightFile] = {}
        self._init_thresholds({
            "split_threshold_mb": 500,
            "weight_max_mb": 500,
        })
        self._split_threshold = self._get_threshold("split_threshold_mb") * 1024 * 1024
        self._weight_max = self._get_threshold("weight_max_mb") * 1024 * 1024
        self._cfg = section

    @classmethod
    def get_instance(cls, config_path: Optional[str] = None) -> "CleansingScanner":
        key = config_path or "default"
        if key not in cls._instances:
            with cls._lock:
                if key not in cls._instances:
                    cls._instances[key] = cls(config_path)
        return cls._instances[key]

    def scan_and_clean(self, dry_run: bool = False) -> TianJieReport:
        start = datetime.now()
        self._cfg = self._config.get("cleansing", {})
        enabled = self._cfg.get("enabled", True)
        scan_on_startup = self._cfg.get("scan_on_startup", True)
        if not enabled:
            _logger.info("[天洁] 已禁用")
            return TianJieReport(timestamp=start.isoformat(), scanned_weights=0,
                                 cleaned_weights=0, scanned_datasets=0, split_datasets=0,
                                 total_input_mb=0, total_output_mb=0)
        if not scan_on_startup and not dry_run:
            _logger.info("[天洁] scan_on_startup=false，跳过")
            return TianJieReport(timestamp=start.isoformat(), scanned_weights=0,
                                 cleaned_weights=0, scanned_datasets=0, split_datasets=0,
                                 total_input_mb=0, total_output_mb=0)

        _logger.info("[天洁] 开始扫描...")
        weight_results = self._scan_and_clean_weights(dry_run)
        dataset_results = self._scan_and_split_datasets(dry_run)

        elapsed = (datetime.now() - start).total_seconds()
        total_input = sum(w.size_bytes for w in weight_results) + sum(d.size_bytes for d in dataset_results)
        total_output = sum(
            os.path.getsize(w.output_path) for w in weight_results
            if w.output_path and os.path.exists(w.output_path)
        )

        report = TianJieReport(
            timestamp=start.isoformat(),
            scanned_weights=len(weight_results),
            cleaned_weights=sum(1 for w in weight_results if w.status == "cleaned"),
            scanned_datasets=len(dataset_results),
            split_datasets=sum(1 for d in dataset_results if d.status == "split"),
            total_input_mb=total_input / (1024 * 1024),
            total_output_mb=total_output / (1024 * 1024),
            weight_details=[self._weight_to_dict(w) for w in weight_results],
            dataset_details=[self._dataset_to_dict(d) for d in dataset_results],
        )
        report.report_path = self._write_report(report)
        _logger.info(
            "[天洁] 完成(%.1fs): 权重%d/%d 数据集%d/%d 输入%.1fMB 输出%.1fMB",
            elapsed, report.cleaned_weights, report.scanned_weights,
            report.split_datasets, report.scanned_datasets,
            report.total_input_mb, report.total_output_mb,
        )
        return report

    def _scan_and_clean_weights(self, dry_run: bool) -> List[WeightFile]:
        weight_dir = self._resolve_dir("external_weights")
        if not os.path.isdir(weight_dir):
            _logger.info("[天洗] 目录不存在: %s", weight_dir)
            return []
        self._cleanup_old_refined_weights(dry_run)
        weight_files = self._discover_weight_files(weight_dir)
        results = []
        for wf in weight_files:
            try:
                if dry_run:
                    wf.status = "dry_run"
                    wf.output_path = self._predict_output(wf)
                else:
                    ok, output_path = self._clean_weight(wf)
                    wf.status = "cleaned" if ok else "error"
                    wf.output_path = output_path or ""
                results.append(wf)
            except Exception as e:
                wf.status = "error"
                wf.error = str(e)[:120]
                results.append(wf)
        return results

    def _cleanup_old_refined_weights(self, dry_run: bool) -> Dict[str, int]:
        refined_root = os.path.join(self._project_root, "data", "weights", "refined")
        stats = {"examined": 0, "deleted": 0, "kept_recent": 0, "errors": 0}
        if not os.path.isdir(refined_root):
            return stats
        now = time.time()
        max_age_days = self._cfg.get("weight_cleaner", {}).get("keep_days", 3)
        max_age_seconds = max_age_days * 24 * 3600
        max_files_per_category = self._cfg.get("weight_cleaner", {}).get("max_files_per_category", 50)
        by_category = {}
        for dirpath, _, filenames in os.walk(refined_root):
            for fname in filenames:
                fpath = os.path.join(dirpath, fname)
                try:
                    stats["examined"] += 1
                    ftime = os.path.getmtime(fpath)
                    age = now - ftime
                    if age > max_age_seconds:
                        if not dry_run:
                            os.remove(fpath)
                        stats["deleted"] += 1
                        continue
                    category = os.path.basename(dirpath)
                    if category not in by_category:
                        by_category[category] = []
                    by_category[category].append((fpath, ftime))
                    stats["kept_recent"] += 1
                except Exception as e:
                    _logger.debug("_cleanup_old_refined_weights 执行失败: %s", e)
                    stats["errors"] += 1
        for cat, files in by_category.items():
            if len(files) > max_files_per_category:
                files.sort(key=lambda x: x[1])
                for fpath, _ in files[:-max_files_per_category]:
                    try:
                        if not dry_run:
                            os.remove(fpath)
                        stats["deleted"] += 1
                        stats["kept_recent"] -= 1
                    except Exception as e:
                        _logger.debug("_cleanup_old_refined_weights 执行失败: %s", e)
                        stats["errors"] += 1
        if stats["deleted"] > 0:
            _logger.info("[天洗] 清理了 %d 个过期权重文件 (保留 %d 个最近版本)",
                        stats["deleted"], stats["kept_recent"])
        return stats

    def _discover_weight_files(self, root_dir: str) -> List[WeightFile]:
        results = []
        root_path = os.path.normpath(root_dir)
        refined_path = os.path.normpath(
            os.path.join(self._project_root, "data", "weights", "refined"))
        for dirpath, _, filenames in os.walk(root_dir):
            if os.path.normpath(dirpath).startswith(refined_path):
                continue
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext not in self.FORMAT_HANDLERS and ext not in [".onnx", ".bin"]:
                    continue
                fpath = os.path.join(dirpath, fname)
                rel = os.path.relpath(fpath, self._project_root)
                category = self._infer_category(rel)
                version = self._infer_version(rel, fname)
                name = self._sanitize_name(os.path.splitext(fname)[0])
                try:
                    size_bytes = os.path.getsize(fpath)
                except OSError as e:
                    _logger.warning("_discover_weight_files 执行失败: %s", e)
                    continue
                results.append(WeightFile(
                    original_path=fpath,
                    python_path=rel.replace("\\", "/").replace("/", "."),
                    category=category, version=version, name=name,
                    format=ext, size_bytes=size_bytes,
                ))
        return results

    def _infer_category(self, rel_path: str) -> str:
        cmap = self._cfg.get("weight_cleaner", {}).get("category_map", {})
        for prefix, cat in cmap.items():
            if prefix.replace("\\", "/") in rel_path.replace("\\", "/"):
                return cat
        return "core"

    def _infer_version(self, rel_path: str, fname: str) -> str:
        patterns = [r"v?(\d+\.\d+\.\d+)", r"(\d+\.\d+\.\d+)"]
        for pat in patterns:
            m = re.search(pat, fname)
            if m:
                return m.group(1)
        for pat in patterns:
            m = re.search(pat, rel_path)
            if m:
                return m.group(1)
        return "unknown"

    def _sanitize_name(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", name)

    def _predict_output(self, wf: WeightFile) -> str:
        # 使用内容哈希而非时间戳，避免重复文件堆积
        content_hash = self._compute_weight_hash(wf.original_path)
        fname = f"{wf.name}_{wf.version}_{content_hash[:16]}.wnpz"
        return os.path.join(self._project_root, "data", "weights", "refined",
                           wf.category, wf.version, fname)

    def _compute_weight_hash(self, path: str) -> str:
        """计算权重文件内容哈希"""
        import hashlib
        h = hashlib.md5()
        try:
            with open(path, 'rb') as f:
                while True:
                    chunk = f.read(8192)
                    if not chunk:
                        break
                    h.update(chunk)
        except Exception as e:
            _logger.warning("_compute_weight_hash 执行失败: %s", e)
            h.update(path.encode())
        return h.hexdigest()

    def _clean_weight(self, wf: WeightFile) -> Tuple[bool, str]:
        # 使用内容哈希作为文件名，相同内容覆盖，避免重复堆积
        content_hash = self._compute_weight_hash(wf.original_path)
        out_dir = os.path.join(self._project_root, "data", "weights", "refined",
                               wf.category, wf.version)
        os.makedirs(out_dir, exist_ok=True)
        fname = f"{wf.name}_{wf.version}_{content_hash[:16]}.wnpz"
        out_path = os.path.join(out_dir, fname)

        # 如果已存在相同哈希的文件，跳过
        if os.path.exists(out_path):
            wf.status = "skipped"
            wf.error = "Same content already exists"
            return True, out_path

        ext = wf.format.lower()
        handler = self.FORMAT_HANDLERS.get(ext)
        if not handler:
            wf.error = f"Unsupported format: {ext}"
            return False, ""

        tensors = getattr(self, handler)(wf.original_path)
        if not tensors:
            wf.error = "No tensors extracted"
            return False, ""

        if self._is_duplicate_weight(tensors, out_dir):
            wf.status = "skipped"
            wf.error = "Duplicate content skipped"
            return True, out_path

        self._save_wnpz(out_path, tensors, wf)
        return True, out_path

    def _is_duplicate_weight(self, tensors: List[Tuple[str, str, Any]],
                             out_dir: str) -> bool:
        import numpy as np
        try:
            content_hash = hashlib.md5()
            for name, dtype, arr in tensors:
                content_hash.update(str(name).encode())
                if isinstance(arr, np.ndarray):
                    content_hash.update(arr.tobytes())
            target_hash = content_hash.hexdigest()

            existing_hashes = getattr(self, "_weight_hash_cache", set())
            if target_hash in existing_hashes:
                return True
            existing_hashes.add(target_hash)
            self._weight_hash_cache = existing_hashes
            return False
        except Exception as e:
            _logger.warning("_is_duplicate_weight 执行失败: %s", e)
            return False

    def _extract_numpy(self, fpath: str) -> List[Tuple[str, str, Any]]:
        import numpy as np
        arr = np.load(fpath, allow_pickle=True)
        if isinstance(arr, np.ndarray):
            return [("weight", str(arr.dtype), arr)]
        results = []
        for key in arr.files:
            results.append((key, str(arr[key].dtype), arr[key]))
        return results

    def _extract_torch(self, fpath: str) -> List[Tuple[str, str, Any]]:
        try:
            import torch
            state = torch.load(fpath, map_location="cpu", weights_only=False)
            results = []
            if isinstance(state, dict):
                for key, val in state.items():
                    if isinstance(val, torch.Tensor):
                        results.append((key, str(val.dtype), val.numpy()))
            return results
        except Exception as e:
            _logger.warning("_extract_torch 执行失败: %s", e)
            return []

    def _extract_safetensors(self, fpath: str) -> List[Tuple[str, str, Any]]:
        try:
            from safetensors import safe_open
            results = []
            with safe_open(fpath, framework="numpy"):
                for key in range(10):
                    try:
                        t = safe_open(fpath).get_tensor(f"tensor_{key}")
                        results.append((f"tensor_{key}", str(t.dtype), t))
                    except Exception as e:
                        _logger.warning("_extract_safetensors 执行失败: %s", e)
                        break
            return results
        except Exception as e:
            _logger.warning("_extract_safetensors 执行失败: %s", e)
            return []

    def _save_wnpz(self, out_path: str, tensors: List[Tuple[str, str, Any]], wf: WeightFile):
        import numpy as np
        if out_path.endswith(".wnpz"):
            out_path = out_path[:-5] + ".npz"
        elif not out_path.endswith(".npz"):
            out_path = out_path + ".npz"
        total_size = sum(t[2].nbytes for t in tensors if hasattr(t[2], "nbytes"))
        if total_size <= self._weight_max:
            arrays = {name: arr for name, dtype, arr in tensors}
            np.savez_compressed(out_path, **arrays)
        else:
            shard_size = self._weight_max // max(len(tensors), 1)
            for i, (name, dtype, arr) in enumerate(tensors):
                shard_name = f"shard_{i:06d}"
                shard_path = out_path.replace(".npz", f"_{shard_name}.npz")
                np.savez_compressed(shard_path, **{name: arr})

    def _scan_and_split_datasets(self, dry_run: bool) -> List[SplitFile]:
        scan_dir = self._resolve_dir("external_datasets")
        if not os.path.isdir(scan_dir):
            _logger.info("[天灾] 目录不存在: %s", scan_dir)
            return []
        large_files = []
        for entry in os.scandir(scan_dir):
            if entry.is_file() and entry.stat().st_size > self._split_threshold:
                large_files.append(entry.path)
        results = []
        for fpath in sorted(large_files):
            try:
                fname = os.path.basename(fpath)
                size = os.path.getsize(fpath)
                sf = SplitFile(original_path=fpath, name=fname, size_bytes=size)
                if dry_run:
                    sf.status = "dry_run"
                else:
                    parts = self._split_file(fpath)
                    sf.parts = parts
                    sf.status = "split" if parts else "error"
                results.append(sf)
            except Exception as e:
                results.append(SplitFile(original_path=fpath, name=os.path.basename(fpath),
                                        size_bytes=0, status="error", error=str(e)[:120]))
        return results

    def _split_file(self, fpath: str, chunk_size_mb: int = 500) -> List[str]:
        chunk_size = chunk_size_mb * 1024 * 1024
        fname = os.path.basename(fpath)
        dir_name = os.path.dirname(fpath)
        if not dir_name:
            dir_name = "."
        parts = []
        chunk_number = 1
        with open(fpath, "rb") as f:
            while True:
                chunk_data = f.read(chunk_size)
                if not chunk_data:
                    break
                part_name = f"{fname}.part{chunk_number:03d}"
                part_path = os.path.join(dir_name, part_name)
                with open(part_path, "wb") as out:
                    out.write(chunk_data)
                parts.append(part_path)
                _logger.info("[天灾] 已拆分: %s", part_name)
                chunk_number += 1
        if self._cfg.get("cleanup", {}).get("delete_source_after_split"):
            os.remove(fpath)
            _logger.info("[天灾] 已删除原文件: %s", fname)
        return parts

    def _resolve_dir(self, key: str) -> str:
        cfg_map = {
            "external_weights": ("scan_dirs", "external_weights"),
            "external_datasets": ("scan_dirs", "external_datasets"),
        }
        section, sub_key = cfg_map.get(key, (key, key))
        rel = self._cfg.get(section, {}).get(sub_key, "")
        if os.path.isabs(rel):
            return rel
        return os.path.join(self._project_root, rel)

    def _weight_to_dict(self, w: WeightFile) -> Dict[str, Any]:
        return {
            "original": w.original_path,
            "output": w.output_path,
            "category": w.category,
            "version": w.version,
            "format": w.format,
            "size_mb": round(w.size_bytes / (1024 * 1024), 2),
            "status": w.status,
            "shape": w.shape,
            "dtype": w.dtype,
            "error": w.error,
        }

    def _dataset_to_dict(self, d: SplitFile) -> Dict[str, Any]:
        return {
            "original": d.original_path,
            "parts": d.parts,
            "size_mb": round(d.size_bytes / (1024 * 1024), 2),
            "status": d.status,
            "error": d.error,
        }

    def _resolve_report_path(self) -> str:
        report_path = self._cfg.get("report_path", "logs/output/cleansing_report.json")
        if os.path.isabs(report_path):
            return report_path
        return os.path.join(self._project_root, report_path)

    def _write_report(self, report: TianJieReport) -> str:
        report_path = self._resolve_report_path()
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "timestamp": report.timestamp,
            "scanned_weights": report.scanned_weights,
            "cleaned_weights": report.cleaned_weights,
            "scanned_datasets": report.scanned_datasets,
            "split_datasets": report.split_datasets,
            "total_input_mb": round(report.total_input_mb, 2),
            "total_output_mb": round(report.total_output_mb, 2),
            "weight_details": report.weight_details,
            "dataset_details": report.dataset_details,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        _logger.info("[天洁] 报告已写入: %s", report_path)
        return report_path


def get_cleansing_scanner(config_path: Optional[str] = None) -> CleansingScanner:
    return CleansingScanner.get_instance(config_path)

TianJieScanner = CleansingScanner  # [品牌兼容] 旧名别名指向同一类（新代码请用 CleansingScanner）

get_tian_jie_scanner = get_cleansing_scanner  # [品牌兼容] 旧名别名（见 configs/common/registries/symbol_concept_mapping.yaml）
