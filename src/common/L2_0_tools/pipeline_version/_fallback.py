# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from ._fingerprint import compute_pipeline_fingerprint
from ._manifest import (
    GlobalManifest,
    get_signature_dir,
    load_global_manifest,
    save_global_manifest,
)

logger = logging.getLogger("PipelineFingerprint")


@dataclass
class PipelineVersionMatch:
    is_aligned: bool
    current_hash: str
    stored_hash: str
    severity: str
    match_level: str = ""
    signature_dir: str = ""
    details: dict = field(default_factory=dict)
    message: str = ""


def resolve_weights_with_fallback(
    base_dir: str = path_canon.canonicalize("data/weights/refined"),
    project_root: str = ".",
    config_files: List[str] = None,
    strict: bool = False,
) -> Optional[str]:
    fp = compute_pipeline_fingerprint(project_root, config_files)
    current_short = fp["short_hash"]
    root = Path(project_root)

    gm = load_global_manifest(base_dir, project_root)
    sigs = gm.signature_to_weights

    sig_dir = get_signature_dir(base_dir, current_short)
    if current_short in sigs and (root / sig_dir).exists():
        return sig_dir

    if current_short in gm.compatibility_map:
        compat = gm.compatibility_map[current_short]
        sig_dir_c = get_signature_dir(base_dir, compat)
        if compat in sigs and (root / sig_dir_c).exists():
            logger.warning(
                "使用兼容权重: current=%s → compat=%s", current_short, compat)
            return sig_dir_c

    auto_compat = _detect_interface_compat(
        fp, gm, base_dir, project_root)
    if auto_compat:
        logger.info("自动兼容检测: current=%s → compat=%s",
                      current_short, auto_compat)
        return get_signature_dir(base_dir, auto_compat)

    default = gm.default_signature
    if default and default in sigs:
        sig_dir_d = get_signature_dir(base_dir, default)
        if (root / sig_dir_d).exists():
            logger.warning(
                "降级到默认权重: current=%s default=%s", current_short, default)
            return sig_dir_d

    if not strict:
        logger.warning("无可用权重: current=%s → 从零初始化", current_short)

    return None


def _detect_interface_compat(
    fp: dict, gm: GlobalManifest,
    base_dir: str, project_root: str,
) -> Optional[str]:
    current_iv = fp["metadata"].get("plugin_interface_versions", {})
    if not current_iv:
        return None

    for stored_hash, entry in gm.signature_to_weights.items():
        stored_iv = entry.get("interface_versions", {})
        if not stored_iv:
            continue
        if current_iv == stored_iv:
            sig_dir = get_signature_dir(base_dir, stored_hash)
            if (Path(project_root) / sig_dir).exists():
                return stored_hash

    return None


def register_compatibility(
    new_hash: str, old_hash: str,
    base_dir: str, project_root: str = ".",
) -> bool:
    gm = load_global_manifest(base_dir, project_root)
    if old_hash not in gm.signature_to_weights:
        logger.warning("旧签名 %s 没有已存储的权重", old_hash)
        return False
    gm.compatibility_map[new_hash] = old_hash
    save_global_manifest(gm, base_dir, project_root)
    logger.info("兼容映射已注册: %s → %s", new_hash, old_hash)
    return True

