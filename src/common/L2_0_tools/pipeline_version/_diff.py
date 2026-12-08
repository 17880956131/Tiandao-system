# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List

from ._fingerprint import compute_pipeline_fingerprint


def diff_pipeline_versions(
    hash_a: str,
    hash_b: str,
    project_root: str = ".",
    config_files: List[str] = None,
) -> dict:
    current = compute_pipeline_fingerprint(project_root, config_files)
    info = current.get("metadata", {})
    per_file = current.get("config_files", {})
    changed_files = {
        rel: h for rel, h in per_file.items()
        if h not in ("MISSING",) and not h.startswith("ERROR")}
    return {
        "current_hash": current["pipeline_hash"][:16],
        "compared_hash": hash_a[:16] if len(hash_a) > 16 else hash_a,
        "config_files": len(changed_files),
        "modules": len(info.get("module_keys", [])),
        "plugins": len(info.get("plugin_ids", [])),
        "plugin_ids": info.get("plugin_ids", [])[:20],
        "verdict": "通过" if current["pipeline_hash"][:16] == hash_a[:16]
                   else "不匹配",
    }
