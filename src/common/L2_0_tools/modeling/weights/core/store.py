# -*- coding: utf-8 -*-
"""CoreWeightStore — 核心架构权重分离存储 (归一化方案)

核心思想:
  核心模型架构固定，外围插件可插拔。
  权重按此分层独立存储，互不干扰。

目录:
  weights/core/{core_model_ver}/          ← 核心模型权重 (仅随核心版本升级变化)
  weights/plugins/{plugin_id}/{version}/  ← 每个插件独立
  weights/refined/{core_ver}/             ← 精炼后的核心权重
  weights/refined/plugins/{id}/{ver}/     ← 精炼后的插件权重

分离收益:
  - 增删插件不会导致核心权重"对不齐"
  - 核心权重跨 pipeline 组合通用
  - 插件可独立升级权重，不影响其他模块
  - 版本管理仅需关注核心模型升级

与 pipeline_version.py 的关系:
  pipeline_version → 签名 = hash(module_integration.yaml ONLY)
  插件组合 → 不影响签名 → 核心权重始终匹配
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.constants.path_constants import CONFIG_DIR, WEIGHTS_DIR

logger = logging.getLogger("CoreWeightStore")

# =============================================================================
# 核心模型版本提取
# =============================================================================

def _resolve_integration_path() -> Path:
    """P327 批次34：优先用路由定位集成主配置；路由不可用则回退 CONFIG_DIR（降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("module_integration", required=False)
        if routed:
            return Path(routed)
    except Exception as e:
        logger.warning("_resolve_integration_path 操作失败: %s", e)
    return CONFIG_DIR / "module_integration.yaml"


def get_core_model_version(project_root: str = ".") -> str:
    """从 module_integration.yaml 提取核心模型版本"""
    try:
        import yaml
        with open(_resolve_integration_path(), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return str(cfg.get("version", "0.0.0"))
    except Exception:
        return "0.0.0"


def get_core_modules(project_root: str = ".") -> List[str]:
    """提取核心模块列表 (非插件部分)"""
    try:
        import yaml
        with open(_resolve_integration_path(), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        modules = cfg.get("modules", {})
        return sorted(modules.keys())
    except Exception:
        return []


# =============================================================================
# 目录路径
# =============================================================================

def core_weight_dir(project_root: str = ".", create: bool = False) -> Path:
    ver = get_core_model_version(project_root)
    p = Path(project_root) / "weights" / "core" / ver
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def refined_core_dir(project_root: str = ".", create: bool = False) -> Path:
    ver = get_core_model_version(project_root)
    p = Path(project_root) / "weights" / "refined" / "core" / ver
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def plugin_weight_dir(plugin_id: str, plugin_version: str,
                       project_root: str = ".", create: bool = False,
                       refined: bool = False) -> Path:
    base = "refined" if refined else ""
    if base:
        p = Path(project_root) / "weights" / base / "plugins" / plugin_id / plugin_version
    else:
        p = Path(project_root) / "weights" / "plugins" / plugin_id / plugin_version
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


# =============================================================================
# 核心权重清单
# =============================================================================

@dataclass
class CoreWeightManifest:
    core_model_ver: str
    timestamp: float = field(default_factory=time.time)
    timestamp_iso: str = ""
    weight_files: Dict[str, dict] = field(default_factory=dict)
    total_size_mb: float = 0.0

    def to_dict(self) -> dict:
        return {
            "core_model_ver": self.core_model_ver,
            "timestamp": self.timestamp,
            "timestamp_iso": self.timestamp_iso or time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(self.timestamp)),
            "weight_files": self.weight_files,
            "total_size_mb": self.total_size_mb,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CoreWeightManifest":
        return cls(
            core_model_ver=data.get("core_model_ver", ""),
            timestamp=data.get("timestamp", 0),
            timestamp_iso=data.get("timestamp_iso", ""),
            weight_files=data.get("weight_files", {}),
            total_size_mb=data.get("total_size_mb", 0.0),
        )


def save_core_manifest(manifest: CoreWeightManifest, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "core_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)


def load_core_manifest(directory: Path) -> Optional[CoreWeightManifest]:
    mp = directory / "core_manifest.json"
    if not mp.exists():
        return None
    with open(mp, "r", encoding="utf-8") as f:
        return CoreWeightManifest.from_dict(json.load(f))


# =============================================================================
# 插件权重清单
# =============================================================================

@dataclass
class PluginWeightManifest:
    plugin_id: str
    plugin_version: str
    interface_version: int = 1
    timestamp: float = field(default_factory=time.time)
    weight_files: Dict[str, dict] = field(default_factory=dict)
    total_size_mb: float = 0.0

    def to_dict(self) -> dict:
        return {
            "plugin_id": self.plugin_id,
            "plugin_version": self.plugin_version,
            "interface_version": self.interface_version,
            "timestamp": self.timestamp,
            "timestamp_iso": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(self.timestamp)),
            "weight_files": self.weight_files,
            "total_size_mb": self.total_size_mb,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PluginWeightManifest":
        return cls(
            plugin_id=data.get("plugin_id", ""),
            plugin_version=data.get("plugin_version", "0.0.0"),
            interface_version=data.get("interface_version", 1),
            timestamp=data.get("timestamp", 0),
            weight_files=data.get("weight_files", {}),
            total_size_mb=data.get("total_size_mb", 0.0),
        )


def save_plugin_manifest(manifest: PluginWeightManifest, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "plugin_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)


def load_plugin_manifest(directory: Path) -> Optional[PluginWeightManifest]:
    mp = directory / "plugin_manifest.json"
    if not mp.exists():
        return None
    with open(mp, "r", encoding="utf-8") as f:
        return PluginWeightManifest.from_dict(json.load(f))


# =============================================================================
# 归一化签名: 仅取决于核心模型版本
# =============================================================================

def compute_normalized_signature(project_root: str = ".") -> str:
    """归一化签名: 只对核心模型版本做哈希

    插件组合不影响签名 → 同一核心权重的任何插件组合签名相同
    """
    import hashlib
    core_ver = get_core_model_version(project_root)
    core_mods = get_core_modules(project_root)
    h = hashlib.sha256()
    h.update(b"core:" + core_ver.encode("utf-8"))
    for m in core_mods:
        h.update(b":" + m.encode("utf-8"))
    return h.hexdigest()[:16]


# =============================================================================
# 启动校验: 核心权重版本 vs 当前核心配置
# =============================================================================

@dataclass
class CoreAlignmentResult:
    is_aligned: bool
    current_ver: str
    stored_ver: str
    severity: str
    core_dir: str = ""
    plugin_statuses: Dict[str, str] = field(default_factory=dict)
    message: str = ""


def check_core_weight_alignment(
    project_root: str = ".",
    strict: bool = True,
) -> CoreAlignmentResult:
    """校验核心权重版本与当前核心配置是否一致

    与 pipeline_version.check_pipeline_alignment 的区别:
      - pipeline_version: 把插件组合也算进签名 → 增删插件就"不对齐"
      - 本函数: 只看核心模型版本 → 增删插件不影响对齐结果
    """
    current_ver = get_core_model_version(project_root)
    cdir = refined_core_dir(project_root)
    manifest = load_core_manifest(cdir)

    if manifest is None:
        cdir = core_weight_dir(project_root)
        manifest = load_core_manifest(cdir)

    if manifest is None:
        return CoreAlignmentResult(
            is_aligned=True,
            current_ver=current_ver,
            stored_ver="NONE",
            severity="ok",
            message="无已有核心权重，首次运行",
        )

    stored_ver = manifest.core_model_ver

    if current_ver == stored_ver:
        return CoreAlignmentResult(
            is_aligned=True,
            current_ver=current_ver,
            stored_ver=stored_ver,
            severity="ok",
            core_dir=str(cdir),
            message="核心权重版本匹配: %s" % current_ver,
        )

    return CoreAlignmentResult(
        is_aligned=False,
        current_ver=current_ver,
        stored_ver=stored_ver,
        severity="error" if strict else "warn",
        core_dir=str(cdir),
        message=(
            "核心权重版本不匹配!\n"
            "  权重版本: %s\n"
            "  当前配置: %s\n"
            "  → module_integration.yaml 的 version 字段已变更\n"
            "  → 建议: 重新训练或运行 migrate_weights()"
        ) % (stored_ver, current_ver),
    )


def check_plugin_weight_alignment(
    plugin_id: str, plugin_version: str,
    project_root: str = ".",
) -> Tuple[bool, str]:
    """检查单个插件的权重版本是否匹配"""
    pdir = plugin_weight_dir(plugin_id, plugin_version, project_root, refined=True)
    manifest = load_plugin_manifest(pdir)
    if manifest is None:
        pdir = plugin_weight_dir(plugin_id, plugin_version, project_root)
        manifest = load_plugin_manifest(pdir)

    if manifest is None:
        return True, "首次加载"

    if manifest.plugin_version == plugin_version:
        return True, "匹配"

    return False, "版本不匹配: 权重=%s 当前=%s" % (
        manifest.plugin_version, plugin_version)


# =============================================================================
# 迁移: 核心版本升级时转换权重
# =============================================================================

def migrate_core_weights(
    from_ver: str, to_ver: str,
    project_root: str = ".",
) -> Tuple[bool, str]:
    """核心模型版本升级: 迁移旧权重到新版本

    规则:
      - 接口兼容升级 (v3.0 → v3.1): 直接复制权重, 更新版本号
      - 架构变化升级 (v3.0 → v4.0): 需实现 migrate_weights() 方法
    """
    old_dir = WEIGHTS_DIR / "refined" / "core" / from_ver
    manifest = load_core_manifest(old_dir)

    if manifest is None:
        old_dir = WEIGHTS_DIR / "core" / from_ver
        manifest = load_core_manifest(old_dir)

    if manifest is None:
        return False, "旧版本 %s 无权重文件 (检查了 data/weights/core/ 和 data/weights/refined/core/)" % from_ver

    new_dir = core_weight_dir(project_root, create=True)

    try:
        from shutil import copy2
        for fname in old_dir.glob("*.wnpz"):
            copy2(str(fname), str(new_dir / fname.name))
        for fname in old_dir.glob("*.npy"):
            copy2(str(fname), str(new_dir / fname.name))

        manifest.core_model_ver = to_ver
        manifest.timestamp = time.time()
        save_core_manifest(manifest, new_dir)
        logger.info("核心权重迁移: %s → %s", from_ver, to_ver)
        return True, "迁移完成"
    except Exception as e:
        return False, str(e)[:200]


# =============================================================================
# 模块信息
# =============================================================================

def get_weight_overview(project_root: str = ".") -> dict:
    """获取完整的权重存储概览"""
    core_dir = refined_core_dir(project_root)
    core_m = load_core_manifest(core_dir)
    if core_m is None:
        core_dir = core_weight_dir(project_root)
        core_m = load_core_manifest(core_dir)

    root = Path(project_root)
    plugin_wdir = root / "weights" / "plugins"
    plugin_rwdir = root / "weights" / "refined" / "plugins"
    plugins: Dict[str, dict] = {}

    for base in [plugin_rwdir, plugin_wdir]:
        if not base.exists():
            continue
        for pid_dir in base.iterdir():
            if not pid_dir.is_dir():
                continue
            for ver_dir in pid_dir.iterdir():
                if not ver_dir.is_dir():
                    continue
                pm = load_plugin_manifest(ver_dir)
                if pm:
                    plugins[pm.plugin_id] = {
                        "version": pm.plugin_version,
                        "interface_ver": pm.interface_version,
                        "size_mb": pm.total_size_mb,
                    }

    return {
        "core_model_ver": get_core_model_version(project_root),
        "core_weights": {
            "version": core_m.core_model_ver if core_m else "NONE",
            "size_mb": core_m.total_size_mb if core_m else 0,
            "files": len(core_m.weight_files) if core_m else 0,
        },
        "plugins": plugins,
        "total_plugins": len(plugins),
    }


__all__ = [
    "get_core_model_version",
    "get_core_modules",
    "compute_normalized_signature",
    "core_weight_dir",
    "refined_core_dir",
    "plugin_weight_dir",
    "save_core_manifest",
    "load_core_manifest",
    "save_plugin_manifest",
    "load_plugin_manifest",
    "check_core_weight_alignment",
    "check_plugin_weight_alignment",
    "migrate_core_weights",
    "get_weight_overview",
    "CoreWeightManifest",
    "PluginWeightManifest",
    "CoreAlignmentResult",
]
