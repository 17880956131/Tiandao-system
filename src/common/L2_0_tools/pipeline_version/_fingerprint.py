# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L1_0_definitions.brand import get_logger

import hashlib
import time
from pathlib import Path
from typing import Dict, List

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get

_DEFAULT_CONFIG_FILES = [
    "configs/systems/integration/module_integration.yaml",
    "configs/common/plugins/plugins.yaml",
    "configs/module_registry",      # Phase 10-补丁17：切片目录（递归 glob [0-9]*.yaml）
    "configs/common/weights/weight_registry.yaml",
    "configs/common/hardware/device_manager.yaml",
]


def _route_config_relpath(rel: str) -> str:
    """P327: .yaml 配置优先用路由表解析实际相对路径；路由不可用时保留原值。"""
    if not rel.endswith(".yaml"):
        return rel
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(Path(rel).stem, required=False)
        if not routed:
            return rel
        root = Path(__file__).resolve().parents[4]
        return Path(routed).relative_to(root).as_posix()
    except Exception:
        return rel


DEFAULT_CONFIG_FILES = [
    _route_config_relpath(p)
    for p in configuration_get('models', 'config_file_list',
                                default=_DEFAULT_CONFIG_FILES)
]

SIG_PREFIX = "sig_"


def compute_config_hash(
    config_files: List[str] = None,
    project_root: str = ".",
    algorithm: str = "sha256",
) -> str:
    files = config_files or DEFAULT_CONFIG_FILES
    hasher = hashlib.new(algorithm)
    root = Path(project_root)
    for rel in sorted(files):
        fpath = root / rel
        if fpath.is_dir():
            # 切片目录：对每个 [0-9]*.yaml 哈希（Phase 10-补丁17）
            sub = sorted(fpath.rglob("[0-9]*.yaml"))
            if not sub:
                hasher.update(b"MISSING:" + rel.encode("utf-8"))
                continue
            for sf in sub:
                rel_sf = rel + "/" + sf.name
                hasher.update(rel_sf.encode("utf-8"))
                try:
                    hasher.update(sf.read_bytes())
                except Exception:
                    hasher.update(b"MISSING:" + rel_sf.encode("utf-8"))
            continue
        if not fpath.exists():
            hasher.update(b"MISSING:" + rel.encode("utf-8"))
            continue
        try:
            with open(fpath, "rb") as f:
                hasher.update(rel.encode("utf-8"))
                hasher.update(f.read())
        except Exception:
            hasher.update(b"ERROR:" + rel.encode("utf-8"))
    return hasher.hexdigest()


def compute_pipeline_fingerprint(
    project_root: str = ".",
    config_files: List[str] = None,
) -> dict:
    files = config_files or DEFAULT_CONFIG_FILES
    root = Path(project_root)
    hasher = hashlib.sha256()
    per_file: Dict[str, str] = {}
    for rel in sorted(files):
        fpath = root / rel
        if not fpath.exists():
            per_file[rel] = "MISSING"
            hasher.update(b"MISSING:" + rel.encode("utf-8"))
            continue
        try:
            with open(fpath, "rb") as f:
                content = f.read()
            per_file[rel] = hashlib.sha256(content).hexdigest()[:12]
            hasher.update(rel.encode("utf-8"))
            hasher.update(content)
        except Exception as e:
            per_file[rel] = "ERROR:" + str(e)[:40]
            hasher.update(b"ERROR:" + rel.encode("utf-8"))

    full_hash = hasher.hexdigest()
    short_hash = full_hash[:12]

    metadata = _extract_config_metadata(root)
    return {
        "pipeline_hash": full_hash,
        "short_hash": short_hash,
        "signature_dir": SIG_PREFIX + short_hash,
        "algorithm": "sha256",
        "computed_at": time.time(),
        "computed_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "config_files": per_file,
        "metadata": metadata,
        "config_file_count": sum(
            1 for v in per_file.values()
            if v not in ("MISSING",) and not v.startswith("ERROR")),
    }


def _extract_config_metadata(root: Path) -> dict:
    metadata = {}
    try:
        import yaml
        mod_path = root / _route_config_relpath("configs/systems/integration/module_integration.yaml")
        if mod_path.exists():
            with open(mod_path, "r", encoding="utf-8") as f:
                mod_cfg = yaml.safe_load(f) or {}
            modules = mod_cfg.get("modules", {})
            metadata["module_count"] = len(modules)
            metadata["module_keys"] = sorted(modules.keys())[:30]

        plugin_path = root / _route_config_relpath("configs/common/plugins/plugins.yaml")
        if plugin_path.exists():
            with open(plugin_path, "r", encoding="utf-8") as f:
                plg_cfg = yaml.safe_load(f) or {}
            plugins_raw = plg_cfg.get("plugins", [])
            metadata["plugin_count"] = len(plugins_raw)
            metadata["plugin_ids"] = sorted(
                p.get("id", p.get("name", "?")) for p in plugins_raw)
            metadata["plugin_interface_versions"] = {}
            for p in plugins_raw:
                pid = p.get("id", p.get("name", ""))
                iv = p.get("interface_version", 1)
                metadata["plugin_interface_versions"][pid] = iv

        metadata["config_versions"] = {
            "module_integration": mod_cfg.get("version", "?")
                if mod_path.exists() else "MISSING",
            "plugins": plg_cfg.get("version", "?")
                if plugin_path.exists() else "MISSING",
        }
    except Exception:
        import traceback; import logging
        get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    return metadata
