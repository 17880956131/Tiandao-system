# -*- coding: utf-8 -*-
"""path_canon — 路径规范查询桥接模块

兼容旧版导入路径 `from common.L5_0_core.path_canon import path_canon`。
真实基础设施在 `common.L1_0_definitions.constants.path_constants`。

本模块在底层 resolve 之上叠加 path_spec.yaml 的两条规则：
  1. aliases: 旧名→新名重定向（如 config→configs）
  2. data_prefix_enforced: weights/checkpoints 等强制加 data/ 前缀

这样 `path_canon.resolve("weights/core")` 返回 "data/weights/core"，
满足 path_spec.yaml 的合规要求。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Dict
import yaml

_logger = logging.getLogger(__name__)

from common.L1_0_definitions.constants.path_constants import (
    resolve as _registry_resolve,
    resolve_rel as _registry_resolve_rel,
    PROJECT_ROOT,
)


# ── 加载 path_spec.yaml 的规则 ──────────────────────────────
_SPEC_FILE = PROJECT_ROOT / "configs" / "path_spec.yaml"  # P327 降级用当前路径
try:
    from common.L3_0_base.config.config_router import get_config_path
    _routed = get_config_path("path_spec", required=False)
    if _routed and Path(_routed).exists():
        _SPEC_FILE = Path(_routed)
except Exception as e:
    _logger.debug("path_spec 配置路由失败，降级默认路径: %s", e)

_ALIASES: Dict[str, str] = {}
_DATA_PREFIX_ENFORCED: list = []

try:
    if _SPEC_FILE.exists():
        _spec = yaml.safe_load(_SPEC_FILE.read_text(encoding="utf-8")) or {}
        _ALIASES = _spec.get("aliases", {}) or {}
        _DATA_PREFIX_ENFORCED = _spec.get("data_prefix_enforced", []) or []
except Exception as e:
    # 规则缺失时降级为纯 registry 查询
    _logger.debug("path_spec 规则加载失败，降级纯 registry 查询: %s", e)


def _apply_rules(key: str) -> str:
    """应用 aliases + data_prefix_enforced 规则，返回规范化后的相对路径字符串。"""
    # 1. 别名重定向：替换第一段
    parts = key.split("/", 1)
    first = parts[0]
    if first in _ALIASES:
        first = _ALIASES[first]
        key = first + ("/" + parts[1] if len(parts) > 1 else "")

    # 2. data_prefix_enforced：第一段在强制列表中 → 加 data/ 前缀
    parts = key.split("/", 1)
    first = parts[0]
    if first in _DATA_PREFIX_ENFORCED:
        key = "data/" + key

    return key


class _PathCanon:
    """路径规范查询对象 — 兼容 `path_canon.resolve(...)` 调用方式"""

    @staticmethod
    def resolve(key: str, default: Optional[str] = None) -> str:
        """返回相对项目根的规范化路径字符串。

        优先级：
          1. path_registry.yaml 中的显式键（如 weights_dir → data/weights）
          2. path_spec.yaml 的 aliases + data_prefix_enforced 规则
          3. 原样返回（锚定到项目根）
        """
        # 先查 registry（识别 weights_dir 等显式键）
        try:
            reg_path = _registry_resolve_rel(key, default)
            if reg_path and key in (
                "weights_dir", "checkpoints_dir", "data_weights_dir",
                "data_checkpoints_dir", "weights", "checkpoints"
            ):
                return reg_path
        except Exception as e:
            _logger.debug("path_registry 显式键查询失败: %s", e)

        # 应用 path_spec 规则
        return _apply_rules(key)

    @staticmethod
    def canonicalize(path: str) -> str:
        """规范化任意硬编码路径字符串（P382）。

        不管代码里写的是什么路径（data/xxx、weights/xxx、cache/xxx），
        都自动应用所有规则：
          1. aliases 重定向（cache → data/cache, log → logs）
          2. data_prefix_enforced 补 data/ 前缀
          3. 去重 data/data/ → data/

        这样不用改 194 处硬编码，加这一层自动规范化就行。

        Args:
            path: 任意路径字符串

        Returns:
            规范化后的路径字符串
        """
        if not path or not isinstance(path, str):
            return path

        # 1. 按 / 分割，应用 aliases 到每一段
        parts = path.replace("\\", "/").split("/")
        result_parts = []
        for i, part in enumerate(parts):
            if i == 0 and part in _ALIASES:
                part = _ALIASES[part]
            result_parts.append(part)

        result = "/".join(result_parts)

        # 2. data_prefix_enforced：第一段在强制列表中 → 加 data/ 前缀
        # 但如果已经有 data/ 前缀了就不加
        first = result.split("/", 1)[0]
        if first in _DATA_PREFIX_ENFORCED and not result.startswith("data/"):
            result = "data/" + result

        # 3. 去重 data/data/ → data/
        while "data/data/" in result:
            result = result.replace("data/data/", "data/")

        return result

    @staticmethod
    def resolve_path(key: str, default: Optional[str] = None) -> Path:
        """返回 Path 对象"""
        return Path(PROJECT_ROOT) / _apply_rules(key)


# 模块级 path_canon 对象 — 兼容 `from ... import path_canon`
path_canon = _PathCanon()

__all__ = ["path_canon", "_PathCanon"]
