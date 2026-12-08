# -*- coding: utf-8 -*-
"""Pipeline 版本管理 - Manifest 序列化

从 pipeline_version.py 提取的 manifest 加载/保存逻辑。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from common.L2_0_tools.pipeline_version._manifest import GlobalManifest, WeightManifest
from common.L5_2_services.pipeline.fingerprint import compute_pipeline_fingerprint

logger = logging.getLogger("PipelineFingerprint")

GLOBAL_MANIFEST_FILENAME = "pipeline_manifest.json"
SIG_PREFIX = "sig_"


def get_signature_dir(base_dir: str, short_hash: str) -> str:
    return "%s/%s%s" % (base_dir, SIG_PREFIX, short_hash)


def load_global_manifest(
    base_dir: str, project_root: str = "."
) -> GlobalManifest:
    """加载全局 manifest"""
    mpath = Path(project_root) / base_dir / GLOBAL_MANIFEST_FILENAME
    if not mpath.exists():
        return GlobalManifest()
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            return GlobalManifest.from_dict(json.load(f))
    except Exception as e:
        logger.warning("加载全局manifest失败: %s", str(e)[:80])
        return GlobalManifest()


def save_global_manifest(
    manifest: GlobalManifest,
    base_dir: str,
    project_root: str = ".",
):
    """保存全局 manifest"""
    out = Path(project_root) / base_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest.updated_at = time.time()
    with open(out / GLOBAL_MANIFEST_FILENAME, "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)


def save_weight_manifest(
    manifest: WeightManifest,
    output_dir: str,
    project_root: str = ".",
) -> str:
    """保存 per-signature 权重 manifest"""
    out = Path(project_root) / output_dir
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)
    return str(mpath)


def load_weight_manifest(
    input_dir: str,
    project_root: str = ".",
) -> Optional[WeightManifest]:
    """加载 per-signature 权重 manifest"""
    mpath = Path(project_root) / input_dir / "manifest.json"
    if not mpath.exists():
        return None
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            return WeightManifest.from_dict(json.load(f))
    except Exception as e:
        logger.warning("加载权重manifest失败: %s", str(e)[:80])
        return None


def bind_pipeline_to_weights(
    weight_dir: str,
    weight_files: dict = None,
    project_root: str = ".",
    config_files: list = None,
    notes: str = "",
) -> str:
    """保存权重时: 将权重写入 per-signature 子目录 + 更新全局 manifest"""
    fp = compute_pipeline_fingerprint(project_root, config_files)
    short_hash = fp["short_hash"]

    sig_dir = get_signature_dir(weight_dir, short_hash)
    root = Path(project_root)

    wm = WeightManifest(
        pipeline_hash=fp["pipeline_hash"],
        short_hash=short_hash,
        weight_files=weight_files or {},
        interface_versions=fp["metadata"].get(
            "plugin_interface_versions", {}),
        notes=notes or "pipeline fingerprint at %s" % fp["computed_at_iso"],
    )
    save_weight_manifest(wm, sig_dir, project_root)

    config_backup = root / sig_dir / "pipeline_config.json"
    config_backup.parent.mkdir(parents=True, exist_ok=True)
    with open(config_backup, "w", encoding="utf-8") as f:
        json.dump(fp, f, indent=2, ensure_ascii=False)

    gm = load_global_manifest(weight_dir, project_root)
    gm.signature_to_weights[short_hash] = {
        "path": sig_dir,
        "size_mb": wm.total_size_mb or (
            sum(f.stat().st_size for f in (root / sig_dir).glob("*.wnpz")) / 1e6
            if (root / sig_dir).exists() else 0),
        "created_at": wm.created_at,
        "created_at_iso": wm.created_at_iso,
        "interface_versions": wm.interface_versions,
    }
    gm.default_signature = short_hash
    save_global_manifest(gm, weight_dir, project_root)

    logger.info("权重已绑定: %s → sig_%s", weight_dir, short_hash)
    return sig_dir


def list_available_signatures(
    base_dir: str, project_root: str = "."
) -> list:
    """列出可用签名"""
    gm = load_global_manifest(base_dir, project_root)
    return sorted(gm.signature_to_weights.keys())


# 需要 time 模块
import time

__all__ = [
    "GlobalManifest",
    "WeightManifest",
    "get_signature_dir",
    "load_global_manifest",
    "save_global_manifest",
    "save_weight_manifest",
    "load_weight_manifest",
    "bind_pipeline_to_weights",
    "list_available_signatures",
    "GLOBAL_MANIFEST_FILENAME",
]
