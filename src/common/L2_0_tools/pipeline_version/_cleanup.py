# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
import shutil
from pathlib import Path

from ._manifest import (
    get_signature_dir,
    load_global_manifest,
    save_global_manifest,
)

logger = logging.getLogger("PipelineFingerprint")


def cleanup_old_signatures(
    base_dir: str,
    project_root: str = ".",
    keep_latest: int = 3,
) -> int:
    gm = load_global_manifest(base_dir, project_root)
    root = Path(project_root)
    removed = 0

    entries = sorted(
        gm.signature_to_weights.items(),
        key=lambda x: x[1].get("created_at", 0))

    if len(entries) <= keep_latest:
        return 0

    for sig, entry in entries[:-keep_latest]:
        if sig == gm.default_signature:
            continue
        sig_path = root / entry.get("path", get_signature_dir(base_dir, sig))
        if sig_path.exists():
            shutil.rmtree(sig_path, ignore_errors=True)
            removed += 1
        del gm.signature_to_weights[sig]

    if removed:
        save_global_manifest(gm, base_dir, project_root)

    logger.info("清理旧签名: 删除 %d 个, 保留 %d 个", removed, len(entries))
    return removed
