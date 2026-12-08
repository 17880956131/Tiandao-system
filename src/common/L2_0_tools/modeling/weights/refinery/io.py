# -*- coding: utf-8 -*-
"""WeightRefinery 输入输出与触发策略

职责:
  - 加载精炼权重 (load_refined_weights)
  - 版本查询 (has_refined_version, get_refined_version)
  - 触发策略 (should_run_by_cron, is_system_idle, should_run_by_backlog)
  - 去重检测 (is_duplicate_version, _load_single_wnpz)
  - 综合触发决策 (should_trigger_refine)
  - CLI
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import struct
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR
from common.L2_0_tools.training.weight.refinery.types import TriggerDecision

logger = logging.getLogger("WeightRefinery")


# ==========================================================================
# 压缩基础
# ==========================================================================

def _decompress_array(data: bytes, shape: tuple, dtype: str) -> np.ndarray:
    arr = np.frombuffer(gzip.decompress(data), dtype=np.dtype(dtype))
    return arr.reshape(shape)


# ==========================================================================
# 加载精炼权重
# ==========================================================================

def load_refined_weights(project_root: str = ".",
                          names: List[str] = None) -> Dict[str, np.ndarray]:
    """归一化加载: 直接到 refined/core/{core_ver}/"""
    try:
        from common.L2_0_tools.modeling.weights.core.store import (
            refined_core_dir, core_weight_dir, get_core_model_version)
        core_ver = get_core_model_version(project_root)
        refined_path = refined_core_dir(project_root)
        if not refined_path.exists() or not (refined_path / "core_manifest.json").exists():
            refined_path = core_weight_dir(project_root)

        manifest_path = refined_path / "core_manifest.json"
        weight_dir = refined_path
    except Exception:
        refined_dir = WEIGHTS_DIR / "refined"
        try:
            from common.L2_0_tools.pipeline_version import (
                resolve_weights_with_fallback)
            resolved = resolve_weights_with_fallback(
                str(WEIGHTS_DIR / "refined"), project_root)
            if resolved is not None:
                resolved_path = Path(project_root) / resolved
                manifest_path = resolved_path / "manifest.json"
                weight_dir = resolved_path
            else:
                return {}
        except Exception:
            manifest_path = refined_dir / "manifest.json"
            weight_dir = refined_dir

    if not manifest_path.exists():
        return {}

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    loaded = {}
    for key in (names or manifest.keys()):
        entry = manifest.get(key)
        if entry is None:
            continue
        fpath = weight_dir / entry["file"]
        if not fpath.exists():
            continue
        try:
            with open(fpath, "rb") as f:
                header = f.read(24)
                if len(header) < 24:
                    continue
                ver, ndim, raw_bytes, comp_bytes = struct.unpack(
                    "<IIQQ", header)
                if ver != 1:
                    continue

                tag = f.read(5)
                if tag != b"SHAPE":
                    continue
                n = struct.unpack("<I", f.read(4))[0]
                shape = tuple(struct.unpack("<" + "I" * n,
                                             f.read(4 * n)))
                tag = f.read(4)
                if tag != b"TYPE":
                    continue
                dt_len = struct.unpack("<I", f.read(4))[0]
                dtype = f.read(dt_len).decode("utf-8")
                tag = f.read(4)
                if tag != b"DATA":
                    continue
                data = f.read(comp_bytes)

            arr = _decompress_array(data, shape, dtype)
            loaded[key] = arr
        except Exception as e:
            logger.warning("加载精炼权重失败 %s: %s", key, str(e)[:60])

    return loaded


def has_refined_version(project_root: str = ".") -> bool:
    vpath = WEIGHTS_DIR / "refined" / "version.json"
    if not vpath.exists():
        return False
    mp = WEIGHTS_DIR / "refined" / "manifest.json"
    return mp.exists()


def get_refined_version(project_root: str = ".") -> Optional[dict]:
    vpath = WEIGHTS_DIR / "refined" / "version.json"
    if not vpath.exists():
        return None
    with open(vpath, "r") as f:
        return json.load(f)


# ==========================================================================
# 触发策略
# ==========================================================================

def should_run_by_cron(cron_expr: str, last_run: float = 0) -> Tuple[bool, str]:
    if not cron_expr or cron_expr.strip() == "":
        return True, "no_cron"
    try:
        import datetime
        now = datetime.datetime.now()
        parts = cron_expr.strip().split()
        if len(parts) != 5:
            return True, "invalid_cron"

        minute, hour, day_month, month, day_week = parts

        def _match(field: str, value: int) -> bool:
            if field == "*":
                return True
            for token in field.split(","):
                if "-" in token:
                    lo, hi = token.split("-")
                    if int(lo) <= value <= int(hi):
                        return True
                elif token == str(value):
                    return True
            return False

        if not _match(minute, now.minute):
            return False, "分钟不匹配: %s vs %d" % (minute, now.minute)
        if not _match(hour, now.hour):
            return False, "小时不匹配: %s vs %d" % (hour, now.hour)
        if not _match(day_month, now.day):
            return False, "日期不匹配: %s vs %d" % (day_month, now.day)
        if not _match(month, now.month):
            return False, "月份不匹配: %s vs %d" % (month, now.month)
        if not _match(day_week, now.weekday()):
            return False, "星期不匹配: %s vs %d" % (day_week, now.weekday())

        if last_run > 0:
            last_dt = datetime.datetime.fromtimestamp(last_run)
            if last_dt.date() == now.date() and now.hour == int(hour) \
                    and int(hour) < 6:
                pass
        return True, "cron_match"
    except Exception as e:
        logger.warning("cron表达式解析失败 '%s': %s", cron_expr, str(e)[:60])
        return True, "cron_parse_error"


def is_system_idle(cpu_threshold: int = 10,
                    gpu_threshold: int = 30) -> Tuple[bool, str]:
    try:
        import psutil
        cpu_pct = psutil.cpu_percent(interval=0.5)
        if cpu_pct > cpu_threshold:
            return False, "CPU忙碌: %.1f%%" % cpu_pct
    except ImportError as e:
        logger.debug("is_system_idle 操作失败: %s", e)
    except Exception:
        import traceback
        get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P877] 弹窗治理
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                try:
                    gpu_pct = int(line.strip())
                    if gpu_pct > gpu_threshold:
                        return False, "GPU忙碌: %d%%" % gpu_pct
                except ValueError as e:
                    logger.debug("is_system_idle 操作失败: %s", e)
    except Exception:
        import traceback
        get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    return True, "idle"


def should_run_by_backlog(source_dirs: List[str],
                           project_root: str = ".",
                           max_files: int = 10) -> Tuple[bool, str]:
    count = 0
    total_mb = 0
    root = Path(project_root)
    for src in source_dirs:
        src_path = root / src
        if not src_path.exists():
            continue
        for fpath in src_path.rglob("*.npy"):
            if "refined" in str(fpath):
                continue
            count += 1
            total_mb += fpath.stat().st_size / 1e6
    if count >= max_files:
        return True, "积压: %d文件, %.1fMB" % (count, total_mb)
    return False, "文件数%d < 阈值%d" % (count, max_files)


# ==========================================================================
# 去重: L2距离相似版本检测
# ==========================================================================

def _load_single_wnpz(fpath: Path) -> Optional[np.ndarray]:
    try:
        with open(fpath, "rb") as f:
            header = f.read(24)
            if len(header) < 24:
                return None
            ver, ndim, raw_bytes, comp_bytes = struct.unpack(
                "<IIQQ", header)
            if ver != 1:
                return None
            tag = f.read(5)
            if tag != b"SHAPE":
                return None
            n = struct.unpack("<I", f.read(4))[0]
            shape = tuple(struct.unpack("<" + "I" * n, f.read(4 * n)))
            f.read(4)
            dt_len = struct.unpack("<I", f.read(4))[0]
            dtype = f.read(dt_len).decode("utf-8")
            f.read(4)
            data = f.read(comp_bytes)
        return _decompress_array(data, shape, dtype)
    except Exception:
        return None


def is_duplicate_version(new_manifest: dict,
                          project_root: str = ".",
                          l2_threshold: float = 0.05) -> Tuple[bool, dict]:
    refined_dir = WEIGHTS_DIR / "refined"
    existing_manifest = refined_dir / "manifest.json"
    if not existing_manifest.exists():
        return False, {"reason": "无已有精炼版本"}

    with open(existing_manifest, "r") as f:
        existing = json.load(f)

    common_keys = set(new_manifest.keys()) & set(existing.keys())
    if not common_keys:
        return False, {"reason": "无共同键，第一个精炼版本"}

    distances = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for key in common_keys:
        new_ent = new_manifest.get(key, {})
        old_ent = existing.get(key, {})
        ns = np.array(new_ent.get("shape", []), dtype=np.float64)
        os_ = np.array(old_ent.get("shape", []), dtype=np.float64)

        if ns.shape != os_.shape or not np.array_equal(ns, os_):
            distances[key] = 999.0
            continue

        new_f = refined_dir / new_ent.get("file", "")
        old_f = refined_dir / old_ent.get("file", "")
        if not new_f.exists() or not old_f.exists():
            continue

        try:
            new_arr = _load_single_wnpz(new_f)
            old_arr = _load_single_wnpz(old_f)
            if new_arr is None or old_arr is None:
                continue

            diff = new_arr.astype(np.float64) - old_arr.astype(np.float64)
            nrm_sq = np.sum(diff ** 2)
            denom = max(np.sum(old_arr.astype(np.float64) ** 2), 1e-8)
            l2_rel = float(np.sqrt(nrm_sq / denom))

            distances[key] = l2_rel
            weight = float(new_arr.size)
            weighted_sum += l2_rel * weight
            total_weight += weight
        except Exception as e:
            logger.debug("L2比较失败 %s: %s", key, str(e)[:40])
            distances[key] = -1.0

    if total_weight == 0:
        return False, {"reason": "无可比较的张量"}

    avg_l2 = weighted_sum / total_weight

    if avg_l2 < l2_threshold:
        return True, {
            "reason": "相似度高 (L2=%.6f < %.4f)" % (avg_l2, l2_threshold),
            "avg_l2_distance": round(avg_l2, 6),
            "threshold": l2_threshold,
            "per_key": {k: round(v, 6) for k, v in distances.items()
                         if v >= 0},
        }

    return False, {
        "reason": "版本差异足够 (L2=%.6f >= %.4f)" % (avg_l2, l2_threshold),
        "avg_l2_distance": round(avg_l2, 6),
        "per_key": {k: round(v, 6) for k, v in distances.items()
                     if v > 0},
    }


# ==========================================================================
# 综合触发决策
# ==========================================================================

def should_trigger_refine(config: dict, project_root: str = ".",
                           last_run: float = 0) -> "TriggerDecision":

    reasons = []

    cron_match, cron_reason = should_run_by_cron(
        config.get("cron_expr", ""), last_run)
    if not cron_match:
        reasons.append(cron_reason)

    idle_match, idle_reason = is_system_idle(
        cpu_threshold=config.get("idle_cpu_threshold", 10),
        gpu_threshold=config.get("idle_gpu_threshold", 30))
    if not idle_match:
        reasons.append(idle_reason)

    backlog_match, backlog_reason = should_run_by_backlog(
        config.get("source_dirs", [str(WEIGHTS_DIR), str(WEIGHTS_DIR / "current")]),
        project_root,
        max_files=config.get("backlog_max_files", 10))
    if not backlog_match:
        reasons.append(backlog_reason)

    all_match = cron_match and idle_match and backlog_match
    reason = "; ".join(reasons) if reasons else "全部条件满足"

    return TriggerDecision(
        should_run=all_match,
        reason=reason,
        cron_match=cron_match,
        idle_match=idle_match,
        backlog_match=backlog_match,
    )


# ==========================================================================
# 快照
# ==========================================================================

def smart_snapshot_hash(project_root: str = ".") -> str:
    hasher = hashlib.sha256()
    root = Path(project_root)
    for src in [WEIGHTS_DIR, WEIGHTS_DIR / "current"]:
        sp = src if isinstance(src, Path) else Path(project_root) / src
        if not sp.exists():
            continue
        for fpath in sorted(sp.rglob("*.npy")):
            if "refined" in str(fpath):
                continue
            hasher.update(str(fpath.relative_to(root)).encode())
            hasher.update(str(fpath.stat().st_size).encode())
            hasher.update(str(fpath.stat().st_mtime).encode())
    return hasher.hexdigest()[:16]
