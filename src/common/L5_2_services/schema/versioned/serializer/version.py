"""版本管理子模块 - SchemaVersionedSerializer 版本相关逻辑"""

from __future__ import annotations

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from .schema_versioned_serializer_types import ArchitectureFingerprint

_log = get_logger("schema_serializer")

HAS_TORCH = False
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError as e:
    _log.debug("模块操作失败: %s", e)


def get_version() -> str:
    """获取当前系统版本"""
    try:
        from common.L1_0_definitions.version import VERSION
        return VERSION
    except ImportError:
        return "0.0.0"


def build_meta(version: int,
               fingerprint: "ArchitectureFingerprint",
               field_map: dict = None) -> dict:
    """
    构建 schema 元数据字典

    Args:
        version: 当前 schema 版本号
        fingerprint: 架构指纹对象
        field_map: 字段映射（可选）

    Returns:
        包含完整 schema 元数据的字典
    """
    branch_names = sorted(fingerprint.enabled_branches.keys())
    meta = {
        "schema_version": version,
        "architecture_fingerprint": fingerprint.fingerprint,
        "config_version": fingerprint.config_version,
        "source_version": get_version(),
        "branch_names": branch_names,
        "merge_dim": fingerprint.merge_dim,
        "created_at": datetime.now().isoformat(),
        "compressed": False,
        "has_torch": HAS_TORCH,
    }
    if field_map:
        meta["field_map"] = field_map
    return meta


def load_history(history_path: str) -> int:
    """
    从历史文件加载最新版本号

    Args:
        history_path: 历史文件路径

    Returns:
        最新版本号，失败返回 1
    """
    try:
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                history = json.load(f)
            return history.get("latest_version", 1)
    except Exception as e:
        _log.debug("load_history 操作失败: %s", e)
    return 1


def save_history(history_path: str,
                 version: int,
                 fingerprint: str,
                 artifacts: List[str]) -> None:
    """
    保存版本历史记录

    Args:
        history_path: 历史文件路径
        version: 当前版本号
        fingerprint: 架构指纹
        artifacts: 本次生成的产物路径列表
    """
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    entry = {
        "version": version,
        "fingerprint": fingerprint,
        "artifacts": artifacts,
        "timestamp": datetime.now().isoformat(),
    }
    history = {"latest_version": version, "entries": []}
    try:
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                history = json.load(f)
    except Exception as e:
        _log.debug("save_history 操作失败: %s", e)
    history["latest_version"] = version
    history["entries"] = (history.get("entries", []) or [])[-99:] + [entry]
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def compute_architecture_report(fp: "ArchitectureFingerprint") -> str:
    """
    生成当前架构报告 (从 trunk_pipeline.yaml 读取)

    Args:
        fp: 架构指纹对象

    Returns:
        Markdown 格式的架构报告
    """
    lines = [
        "# 模型架构报告 (配置驱动)",
        "",
        f"配置来源: `{fp.config_path}`",
        f"配置版本: {fp.config_version}",
        f"指纹: `{fp.fingerprint}`",
        f"合并维度: {fp.merge_dim}",
        "",
        "## 启用分支",
        "",
    ]
    for bid in sorted(fp.enabled_branches.keys()):
        br = fp.enabled_branches[bid]
        lines.append(f"### {bid}")
        lines.append(f"  - class: `{br.get('class_name', '?')}`")
        lines.append(f"  - args: {br.get('args', '{}')}")
        lines.append(f"  - role: {br.get('role', '?')}")
        lines.append("")

    td = fp.trunk_def
    lines.append(f"## 主干模型: `{td.get('class_name', '?')}`")
    lines.append(f"  - args: {td.get('args', '{}')}")
    lines.append("")

    pd = fp.perception_def
    if pd:
        lines.append("## 感知层")
        for ch, chd in pd.items():
            lines.append(f"  - {ch}: source={chd.get('source','?')} dim={chd.get('vec_dim','?')}")
    return "\n".join(lines)


__all__ = [
    "HAS_TORCH",
    "get_version",
    "build_meta",
    "load_history",
    "save_history",
    "compute_architecture_report",
]
