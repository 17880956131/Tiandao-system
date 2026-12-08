# -*- coding: utf-8 -*-
"""Pipeline 版本管理 - 指纹计算

从 pipeline_version.py 提取的指纹计算逻辑。
"""
from __future__ import annotations

import hashlib
import logging
from common.L1_0_definitions.brand import get_logger
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L5_2_services.path.constants import CONFIG_ROOT

logger = logging.getLogger("PipelineFingerprint")

from common.L2_0_tools.pipeline_version._fingerprint import DEFAULT_CONFIG_FILES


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


def _extract_config_metadata(root: Path) -> dict:
    """从配置文件提取元数据"""
    metadata = {}
    try:
        import yaml
        mod_path = CONFIG_ROOT / "module_integration.yaml"
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                mod_path = Path(_routed)
        except Exception as e:
            logger.debug("_extract_config_metadata 操作失败: %s", e)
        if mod_path.exists():
            with open(mod_path, "r", encoding="utf-8") as f:
                mod_cfg = yaml.safe_load(f) or {}
            modules = mod_cfg.get("modules", {})
            metadata["module_count"] = len(modules)
            metadata["module_keys"] = sorted(modules.keys())[:30]

        plugin_path = CONFIG_ROOT / "plugins.yaml"
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("plugins", required=False)
            if _routed:
                plugin_path = Path(_routed)
        except Exception as e:
            logger.debug("_extract_config_metadata 操作失败: %s", e)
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


def compute_pipeline_fingerprint(
    project_root: str = ".",
    config_files: List[str] = None,
) -> dict:
    """计算管道指纹"""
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
        "signature_dir": "sig_" + short_hash,
        "algorithm": "sha256",
        "computed_at": time.time(),
        "computed_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "config_files": per_file,
        "metadata": metadata,
        "config_file_count": sum(
            1 for v in per_file.values()
            if v not in ("MISSING",) and not v.startswith("ERROR")),
    }


__all__ = [
    "compute_config_hash",
    "compute_pipeline_fingerprint",
    "DEFAULT_CONFIG_FILES",
]
