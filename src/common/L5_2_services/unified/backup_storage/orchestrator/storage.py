# -*- coding: utf-8 -*-
"""
统一备份编排器 - 存储相关

负责文件系统的快照操作和存储管理。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L1_0_definitions.brand import get_logger

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

from common.L5_2_services.path.constants import (
    CONFIG_ROOT, WEIGHTS_DIR, KNOWLEDGE_DIR, MEMORIES_DB, SRC_DIR,
)

from common.L4_0_engines.infra.unified.backup_storage._types import VersionManifest


import logging
_logger = logging.getLogger(__name__)
def compute_component_checksums() -> Dict[str, str]:
    """计算组件校验和"""
    COMPONENTS: Dict[str, Tuple[str, List[str]]] = {
        "source": (str(SRC_DIR), ["**/*.py"]),
        "configs": (str(CONFIG_ROOT), ["**/*.yaml", "**/*.yml"]),
        "data_kg": (str(KNOWLEDGE_DIR), ["*.json"]),
        "data_states": ("data/states/", ["*.json", "*.json.gz"]),
        "data_embeddings": ("data/embeddings/", ["*.npy"]),
        "scripts": ("scripts/", ["*.py"]),
    }
    result = {}
    for name, (dir_path, patterns) in COMPONENTS.items():
        hasher = hashlib.sha256()
        base = Path(dir_path)
        if not base.exists():
            continue
        for pat in patterns:
            for f in sorted(base.glob(pat)):
                if f.is_file():
                    hasher.update(f.read_bytes()[:32768])
        result[name] = hasher.hexdigest()[:12]
    return result


def ensure_backup_dirs():
    """确保备份目录存在"""
    Path("backups/manifests").mkdir(parents=True, exist_ok=True)
    Path("backups/full").mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def snapshot_weights(manifest: VersionManifest) -> VersionManifest:
    """快照权重文件到备份目录"""
    if WEIGHTS_DIR.exists() and any(WEIGHTS_DIR.iterdir()):
        dest = Path("backups/full") / manifest.manifest_id / "weights"
        dest.mkdir(parents=True, exist_ok=True)
        for f in WEIGHTS_DIR.glob("*.npy"):
            shutil.copy2(str(f), str(dest / f.name))
        for f in WEIGHTS_DIR.glob("*.npz"):
            shutil.copy2(str(f), str(dest / f.name))
        manifest.weights_version = f"backup_{manifest.manifest_id}"
        manifest.weights_snapshot_id = manifest.weights_version
    return manifest


def snapshot_data(manifest: VersionManifest) -> VersionManifest:
    """快照知识图谱和记忆数据"""
    _integration_cfg = CONFIG_ROOT / "module_integration.yaml"
    # P327: 路由优先，路由不可用则保留原路径（降级）
    try:
        from common.L3_0_base.config.config_router import get_config_path
        _routed = get_config_path("module_integration", required=False)
        if _routed:
            _integration_cfg = Path(_routed)
    except Exception as e:
        _logger.debug("snapshot_data 操作失败: %s", e)
    src_files = [
        str(KNOWLEDGE_DIR / "knowledge_graph.json"),
        str(KNOWLEDGE_DIR / "knowledge_weight_mappings.json"),
        str(MEMORIES_DB),
        str(KNOWLEDGE_DIR.parent / "models" / "model_registry.json"),
        str(_integration_cfg),
    ]
    dest = Path("backups/full") / manifest.manifest_id / "data"
    dest.mkdir(parents=True, exist_ok=True)
    for sf in src_files:
        s = Path(sf)
        if s.exists():
            shutil.copy2(str(s), str(dest / s.name))

    # KG snapshots dir
    kg_snap = KNOWLEDGE_DIR / "snapshots"
    if kg_snap.exists():
        kg_dest = dest / "knowledge_snapshots"
        kg_dest.mkdir(parents=True, exist_ok=True)
        for f in kg_snap.glob("**/*.json"):
            rel = f.relative_to(kg_snap)
            (kg_dest / rel.parent).mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(f), str(kg_dest / rel))
    return manifest


def archive_full_snapshot(manifest: VersionManifest):
    """完整归档快照"""
    dest = Path("backups/full") / manifest.manifest_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "MANIFEST.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        import subprocess
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=".",
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        (dest / "SOURCE_COMMIT.txt").write_text(commit)
    except Exception:
        import logging
        get_logger().debug('skip git commit capture')


def hash_manifest(manifest: VersionManifest) -> str:
    """计算 Manifest 哈希"""
    d = manifest.to_dict()
    d.pop("integrity_checksum", None)
    return hashlib.sha256(
        json.dumps(d, sort_keys=True).encode()
    ).hexdigest()[:16]


def save_manifest(manifest: VersionManifest):
    """保存 Manifest 到文件"""
    path = Path("backups/manifests") / f"{manifest.manifest_id}.json"
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


__all__ = [
    "compute_component_checksums",
    "ensure_backup_dirs",
    "snapshot_weights",
    "snapshot_data",
    "archive_full_snapshot",
    "hash_manifest",
    "save_manifest",
]

