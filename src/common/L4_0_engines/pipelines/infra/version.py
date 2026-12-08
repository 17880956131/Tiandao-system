# -*- coding: utf-8 -*-
"""PipelineFingerprint — 配置版本与权重对齐 (v2: 多签名共存 + 降级链)

问题:
  动态管道（plugin 可增删）→ 配置版本变化 → 旧权重语义不对齐。
  v2 解法: 每个签名独立子目录 + compatibility_map + 降级链。

三层目录:
  refined/                         ← 精炼权重根
    ├─ pipeline_manifest.json     ← 全局索引: signature → 目录 + compat_map
    ├─ sig_a1b2c3d4/
    │   ├─ weight_0.wnpz
    │   ├─ manifest.json
    │   └─ pipeline_config.json    ← 完整配置备份
    └─ sig_e5f6g7h8/
        └─ ...

降级链:
  exact match → compat_map → default_signature → from_scratch

插件 interface_version:
  从 plugins.yaml 提取 interface_version 字段, 用于自动兼容判断。
  interface_version 相同 → minor 参数变化 → 可选标记为兼容。
  interface_version 不同 → 结构变化 → 必须精确匹配。
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.constants.path_constants import CONFIG_DIR
from common.L1_0_definitions.constants.path_constants import resolve
from common.L1_0_definitions.types.pipelines.version_types import AlignmentResult

logger = logging.getLogger("PipelineFingerprint")

from common.L2_0_tools.pipeline_version._fingerprint import DEFAULT_CONFIG_FILES

SIG_PREFIX = "sig_"

# =============================================================================
# 指纹计算
# =============================================================================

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
        except Exception as e:
            logger.warning("compute_config_hash 执行失败: %s", e)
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
        mod_path = CONFIG_DIR / "module_integration.yaml"
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                mod_path = Path(_routed)
        except Exception as e:
            logger.debug("_extract_config_metadata 执行失败: %s", e)
        if mod_path.exists():
            with open(mod_path, "r", encoding="utf-8") as f:
                mod_cfg = yaml.safe_load(f) or {}
            modules = mod_cfg.get("modules", {})
            metadata["module_count"] = len(modules)
            metadata["module_keys"] = sorted(modules.keys())[:30]

        plugin_path = CONFIG_DIR / "plugins.yaml"
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("plugins", required=False)
            if _routed:
                plugin_path = Path(_routed)
        except Exception as e:
            logger.debug("_extract_config_metadata 执行失败: %s", e)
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
    except Exception as e:
        logger.debug("_extract_config_metadata 执行失败: %s", e)
        import traceback; import logging
        get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    return metadata


# =============================================================================
# 全局 manifest (多签名索引)
# =============================================================================

from common.L2_0_tools.pipeline_version._manifest import GlobalManifest  # [P1-cleanup] 去重: 从 canonical 位置导入


GLOBAL_MANIFEST_FILENAME = "pipeline_manifest.json"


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


# =============================================================================
# Per-signature 目录操作
# =============================================================================

from common.L2_0_tools.pipeline_version._manifest import WeightManifest  # [P1-cleanup] 去重: 从 canonical 位置导入


def get_signature_dir(base_dir: str, short_hash: str) -> str:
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
) -> List[str]:
    gm = load_global_manifest(base_dir, project_root)
    return sorted(gm.signature_to_weights.keys())


# =============================================================================
# 启动时降级链加载
# =============================================================================


def resolve_weights_with_fallback(
    base_dir: str = None,
    project_root: str = ".",
    config_files: List[str] = None,
    strict: bool = False,
) -> Optional[str]:
    """降级链: exact → compat → default → None"""
    if base_dir is None:
        base_dir = str(resolve('data_weights_dir', 'data/weights')) + '/refined'
    fp = compute_pipeline_fingerprint(project_root, config_files)
    current_short = fp["short_hash"]
    root = Path(project_root)

    gm = load_global_manifest(base_dir, project_root)
    sigs = gm.signature_to_weights

    # 1. 精确匹配
    sig_dir = get_signature_dir(base_dir, current_short)
    if current_short in sigs and (root / sig_dir).exists():
        return sig_dir

    # 2. compatibility_map
    if current_short in gm.compatibility_map:
        compat = gm.compatibility_map[current_short]
        sig_dir_c = get_signature_dir(base_dir, compat)
        if compat in sigs and (root / sig_dir_c).exists():
            logger.warning(
                "使用兼容权重: current=%s → compat=%s", current_short, compat)
            return sig_dir_c

    # 3. interface_version 自动兼容判断
    auto_compat = _detect_interface_compat(
        fp, gm, base_dir, project_root)
    if auto_compat:
        logger.info("自动兼容检测: current=%s → compat=%s",
                      current_short, auto_compat)
        return get_signature_dir(base_dir, auto_compat)

    # 4. default_signature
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
    """检测自动兼容: 两个签名的 plugin interface_versions 完全相同

    规则: 如果当前配置的所有插件 interface_version 与某个已有签名
          完全相同，则可以安全降级（只是参数微调，结构没变）。
    """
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
    """手动注册兼容关系: 新签名可以使用旧签名的权重"""
    gm = load_global_manifest(base_dir, project_root)
    if old_hash not in gm.signature_to_weights:
        logger.warning("旧签名 %s 没有已存储的权重", old_hash)
        return False
    gm.compatibility_map[new_hash] = old_hash
    save_global_manifest(gm, base_dir, project_root)
    logger.info("兼容映射已注册: %s → %s", new_hash, old_hash)
    return True


# =============================================================================
# 启动时对齐校验
# =============================================================================

def check_pipeline_alignment(
    weight_dir: str = path_canon.canonicalize("data/weights/refined"),
    project_root: str = ".",
    config_files: List[str] = None,
    strict: bool = True,
) -> AlignmentResult:
    fp = compute_pipeline_fingerprint(project_root, config_files)
    current_hash = fp["pipeline_hash"][:16]
    current_short = fp["short_hash"]
    root = Path(project_root)

    resolved = resolve_weights_with_fallback(
        weight_dir, project_root, config_files, strict)

    if resolved is not None:
        wm = load_weight_manifest(resolved, project_root)
        stored_hash = wm.pipeline_hash[:16] if wm else "UNKNOWN"
        return AlignmentResult(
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
    return AlignmentResult(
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
) -> AlignmentResult:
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
    weight_dir: str = None,
    project_root: str = ".",
    extra: dict = None,
):
    if weight_dir is None:
        weight_dir = str(resolve('data_weights_dir', 'data/weights'))
    fpath = bind_pipeline_to_weights(
        weight_dir, extra, project_root,
        notes="auto-bound at checkpoint")
    logger.debug("pipeline指纹已绑定: %s", fpath)


# =============================================================================
# 差异分析
# =============================================================================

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


# =============================================================================
# 清理
# =============================================================================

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


__all__ = [
    "compute_config_hash",
    "compute_pipeline_fingerprint",
    "bind_pipeline_to_weights",
    "check_pipeline_alignment",
    "startup_alignment_check",
    "checkpoint_alignment_bind",
    "diff_pipeline_versions",
    "save_weight_manifest",
    "load_weight_manifest",
    "load_global_manifest",
    "save_global_manifest",
    "GlobalManifest",
    "WeightManifest",
    "AlignmentResult",
    "resolve_weights_with_fallback",
    "register_compatibility",
    "list_available_signatures",
    "cleanup_old_signatures",
    "DEFAULT_CONFIG_FILES",
]

def get_pipeline_version():
    return None

