# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ._fingerprint import compute_pipeline_fingerprint

logger = logging.getLogger("PipelineFingerprint")

GLOBAL_MANIFEST_FILENAME = "pipeline_manifest.json"


@dataclass
class GlobalManifest:
    signature_to_weights: Dict[str, dict] = field(default_factory=dict)
    default_signature: str = ""
    compatibility_map: Dict[str, str] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "signature_to_weights": self.signature_to_weights,
            "default_signature": self.default_signature,
            "compatibility_map": self.compatibility_map,
            "updated_at": self.updated_at,
            "updated_at_iso": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(self.updated_at)),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GlobalManifest":
        return cls(
            signature_to_weights=data.get("signature_to_weights", {}),
            default_signature=data.get("default_signature", ""),
            compatibility_map=data.get("compatibility_map", {}),
            updated_at=data.get("updated_at", time.time()),
        )


def load_global_manifest(
    base_dir: str, project_root: str = "."
) -> GlobalManifest:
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
    out = Path(project_root) / base_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest.updated_at = time.time()
    with open(out / GLOBAL_MANIFEST_FILENAME, "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)


@dataclass
class WeightManifest:
    pipeline_hash: str
    short_hash: str = ""
    created_at: float = field(default_factory=time.time)
    created_at_iso: str = ""
    weight_files: Dict[str, dict] = field(default_factory=dict)
    total_size_mb: float = 0.0
    interface_versions: Dict[str, int] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "pipeline_hash": self.pipeline_hash,
            "short_hash": self.short_hash or self.pipeline_hash[:12],
            "created_at": self.created_at,
            "created_at_iso": self.created_at_iso or time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(self.created_at)),
            "weight_files": self.weight_files,
            "total_size_mb": self.total_size_mb,
            "interface_versions": self.interface_versions,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WeightManifest":
        return cls(
            pipeline_hash=data.get("pipeline_hash", ""),
            short_hash=data.get("short_hash", data.get("pipeline_hash", ""))[:12]
                if data.get("short_hash") else data.get("pipeline_hash", "")[:12],
            created_at=data.get("created_at", 0),
            created_at_iso=data.get("created_at_iso", ""),
            weight_files=data.get("weight_files", {}),
            total_size_mb=data.get("total_size_mb", 0.0),
            interface_versions=data.get("interface_versions", {}),
            notes=data.get("notes", ""),
        )


def get_signature_dir(base_dir: str, short_hash: str) -> str:
    from ._fingerprint import SIG_PREFIX

    return "%s/%s%s" % (base_dir, SIG_PREFIX, short_hash)


def save_weight_manifest(
    manifest: WeightManifest,
    output_dir: str,
    project_root: str = ".",
) -> str:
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
    config_files: List[str] = None,
    notes: str = "",
) -> str:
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
) -> List[str]:
    gm = load_global_manifest(base_dir, project_root)
    return sorted(gm.signature_to_weights.keys())
