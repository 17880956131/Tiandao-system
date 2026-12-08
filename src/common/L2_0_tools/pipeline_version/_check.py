# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
from pathlib import Path
from typing import List

from ._fallback import PipelineVersionMatch, resolve_weights_with_fallback
from ._fingerprint import compute_pipeline_fingerprint
from ._manifest import (
    bind_pipeline_to_weights,
    list_available_signatures,
    load_global_manifest,
    load_weight_manifest,
)

logger = logging.getLogger("PipelineFingerprint")


def check_pipeline_alignment(
    weight_dir: str = path_canon.canonicalize("data/weights/refined"),
    project_root: str = ".",
    config_files: List[str] = None,
    strict: bool = True,
) -> PipelineVersionMatch:
    fp = compute_pipeline_fingerprint(project_root, config_files)
    current_hash = fp["pipeline_hash"][:16]
    current_short = fp["short_hash"]
    root = Path(project_root)

    resolved = resolve_weights_with_fallback(
        weight_dir, project_root, config_files, strict)

    if resolved is not None:
        wm = load_weight_manifest(resolved, project_root)
        stored_hash = wm.pipeline_hash[:16] if wm else "UNKNOWN"
        return PipelineVersionMatch(
            is_aligned=True,
            current_hash=current_hash,
            stored_hash=stored_hash,
            severity="ok",
            match_level="exact" if current_short == stored_hash else "compat",
            signature_dir=resolved,
            details={
                "weight_dir": resolved,
                "weight_count": len(wm.weight_files) if wm else 0,
                "created_at": wm.created_at_iso if wm else "?",
                "config_files": fp["config_files"],
                "module_count": fp["metadata"].get("module_count", 0),
                "plugin_count": fp["metadata"].get("plugin_count", 0),
                "available_signatures": list_available_signatures(
                    weight_dir, project_root),
            },
            message="权重已解析: %s ← %s" % (current_short, stored_hash),
        )

    gm = load_global_manifest(weight_dir, project_root)
    return PipelineVersionMatch(
        is_aligned=False,
        current_hash=current_hash,
        stored_hash="NONE" if not gm.default_signature else gm.default_signature,
        severity="error" if strict else "warn",
        details={
            "available_signatures": list_available_signatures(
                weight_dir, project_root),
            "current_plugin_ids": fp["metadata"].get("plugin_ids", []),
            "config_files": fp["config_files"],
        },
        message=(
            "无兼容权重: 当前签名=%s, 已有签名=%s"
        ) % (current_short, list_available_signatures(weight_dir, project_root)),
    )


def startup_alignment_check(
    project_root: str = ".",
    strict: bool = False,
) -> PipelineVersionMatch:
    result = check_pipeline_alignment(
        project_root=project_root, strict=strict)
    if result.is_aligned:
        if result.match_level == "compat":
            logger.info("pipeline对齐检查通过(兼容): %s", result.message)
        elif result.stored_hash != "NONE":
            logger.info("pipeline对齐检查通过: %s", result.message)
    elif strict:
        logger.error("pipeline对齐检查失败: %s", result.message)
    else:
        logger.warning("pipeline对齐检查: %s", result.message)
    return result


def checkpoint_alignment_bind(
    weight_dir: str = path_canon.canonicalize("data/weights"),
    project_root: str = ".",
    extra: dict = None,
):
    fpath = bind_pipeline_to_weights(
        weight_dir, extra, project_root,
        notes="auto-bound at checkpoint")
    logger.debug("pipeline指纹已绑定: %s", fpath)

