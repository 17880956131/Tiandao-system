# -*- coding: utf-8 -*-
"""
ModelVersionRegistry — 多版本共存模型注册表

与现有 ModelRegistry 的区别：
  - ModelRegistry: 单一 model_id 作 key，后注册覆盖前者
  - ModelVersionRegistry: (model_id, version) 二元组作 key，多版本共存

查找规则（三级降级）：
  1. 精确匹配 (model_id, version)
  2. 版本别名重定向（VERSION_DIFFRACTION → VERSION_ALIAS_REDIRECT）
  3. 降级到 (model_id, "latest") 即默认版本

联动文档：docs/design/全脑模型版本化与API统一专项方案.md
联动配置：configs/model/model_versions.yaml
联动衍射：configs/wiring/name_migration_map.json §version_diffraction
"""

from __future__ import annotations

import logging
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

import yaml

logger = logging.getLogger(__name__)


def _find_project_config(rel_path: str, max_up: int = 8) -> Optional[str]:
    """从本模块位置上溯查找 configs/<rel_path>，返回首个命中的绝对路径。

    替代原先固定上溯 6 层的脆弱写法（层级数易因目录调整而失配）。
    本模块位于 src/common/L4_1_models/base/registry/，项目根在上溯 5 层处。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    cur = here
    for _ in range(max_up):
        candidate = os.path.join(cur, "configs", rel_path)
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(cur)
        if parent == cur:  # 到达文件系统根
            break
        cur = parent
    return None


@dataclass
class VersionRecord:
    """版本记录 — 注册表内一条 (model_id, version) 记录"""
    model_id: str
    version: str
    label: str = ""
    brain_soul_class: str = "BrainSoul"
    brain_soul_path: str = "whole_brain.interfaces.brain_soul.BrainSoul"
    weight_key: str = ""
    default: bool = False
    status: str = "active"  # active / deprecated / experimental / archived
    description: str = ""
    deprecated_since: str = ""
    replaced_by: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DiffractionRule:
    """版本衍射规则 — 从 name_migration_map.json §version_diffraction 加载"""
    model_id: str
    old_version: str
    new_version: str
    reason: str = ""
    deprecated_since: str = ""


class ModelVersionRegistry:
    """多版本共存模型注册表 — (model_id, version) 二元组作 key

    用法：
        registry = ModelVersionRegistry()
        registry.load_from_configs()
        record = registry.get("whole_brain", "1.2")
        # 或降级查找
        record = registry.get("whole_brain", "latest")
    """

    # 单例
    _instance: Optional["ModelVersionRegistry"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._records: Dict[Tuple[str, str], VersionRecord] = {}
        self._diffractions: List[DiffractionRule] = []
        self._initialized = True

    @classmethod
    def reset_instance(cls):
        """重置单例（仅用于测试）"""
        cls._instance = None

    # ── 加载 ──

    def load_from_configs(self,
                          versions_path: Optional[str] = None,
                          diffraction_path: Optional[str] = None) -> int:
        """从配置文件加载版本注册表

        Args:
            versions_path: model_versions.yaml 路径（默认自动探测）
            diffraction_path: name_migration_map.json 路径（默认自动探测）

        Returns:
            加载的版本记录数
        """
        count = 0
        count += self._load_versions(versions_path)
        self._load_diffractions(diffraction_path)
        logger.info("ModelVersionRegistry 加载完成: %d 个版本记录, %d 条衍射规则",
                    len(self._records), len(self._diffractions))
        return count

    def _load_versions(self, versions_path: Optional[str] = None) -> int:
        """从 model_versions.yaml 加载版本记录"""
        if versions_path is None:
            # [P327] 优先走配置路由（model_versions.yaml 可能已迁移到 configs/model/）；
            # 路由不可用时回退上溯探测（L8，不崩）。
            try:
                from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
                versions_path = _get_cfg("model_versions", required=False)
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级探测
                logger.debug("_load_versions 执行失败: %s", e)
                versions_path = None
        if versions_path is None:
            versions_path = _find_project_config("model_versions.yaml")
        if versions_path is None:
            logger.warning("model_versions.yaml 不存在（已上溯探测 configs 目录失败）")
            return 0

        if not os.path.exists(versions_path):
            logger.warning("model_versions.yaml 不存在: %s", versions_path)
            return 0

        with open(versions_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        count = 0
        for model_cfg in cfg.get("models", []):
            model_id = model_cfg.get("model_id", "")
            for v in model_cfg.get("versions", []):
                record = VersionRecord(
                    model_id=model_id,
                    version=v.get("version", ""),
                    label=v.get("label", ""),
                    brain_soul_class=v.get("brain_soul_class", "BrainSoul"),
                    brain_soul_path=v.get("brain_soul_path",
                                          "whole_brain.interfaces.brain_soul.BrainSoul"),
                    weight_key=v.get("weight_key", ""),
                    default=v.get("default", False),
                    status=v.get("status", "active"),
                    description=v.get("description", ""),
                    deprecated_since=v.get("deprecated_since", ""),
                    replaced_by=v.get("replaced_by"),
                )
                self._records[(model_id, record.version)] = record
                count += 1
        return count

    def _load_diffractions(self, diffraction_path: Optional[str] = None) -> int:
        """从 name_migration_map.json §version_diffraction 加载衍射规则"""
        if diffraction_path is None:
            diffraction_path = _find_project_config(
                os.path.join("wiring", "name_migration_map.json"))
            # [P494 修复] _find_project_config 上溯探测失败会返回 None，
            # 若不守卫，os.path.exists(None) 抛 "stat: path should be string... not NoneType"
            if diffraction_path is None:
                logger.warning("name_migration_map.json 不存在（上溯探测失败），跳过衍射规则")
                return 0

        if not os.path.exists(diffraction_path):
            logger.warning("name_migration_map.json 不存在: %s", diffraction_path)
            return 0

        with open(diffraction_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        count = 0
        for entry in cfg.get("version_diffraction", []):
            if entry.get("type") != "VERSION_DIFFRACTION":
                continue
            if entry.get("compat_mode") != "VERSION_ALIAS_REDIRECT":
                continue
            rule = DiffractionRule(
                model_id=entry.get("model_id", ""),
                old_version=entry.get("old_version", ""),
                new_version=entry.get("new_version", ""),
                reason=entry.get("reason", ""),
                deprecated_since=entry.get("deprecated_since", ""),
            )
            self._diffractions.append(rule)
            count += 1
        return count

    # ── 查找（三级降级） ──

    def get(self, model_id: str, version: str = "latest") -> Optional[VersionRecord]:
        """查找版本记录 — 三级降级

        1. version == "latest" → 返回默认版本
        2. 精确匹配 (model_id, version)
        3. 版本别名重定向（VERSION_DIFFRACTION）
        4. 降级到默认版本 + log warning

        Returns:
            VersionRecord 或 None（模型完全不存在时）
        """
        # 1. latest → 默认版本
        if version == "latest":
            return self._get_default(model_id)

        # 2. 精确匹配
        record = self._records.get((model_id, version))
        if record is not None:
            # 若为 deprecated 且存在版本衍射规则，优先重定向到新版本
            # （VERSION_ALIAS_REDIRECT 语义：旧版本请求重定向到新版本，而非返回旧版本）
            if record.status == "deprecated":
                redirected = self._apply_diffraction(model_id, version)
                if redirected is not None and redirected.version != version:
                    logger.info(
                        "版本衍射: %s/%s → %s/%s (deprecated+VERSION_ALIAS_REDIRECT)",
                        model_id, version, model_id, redirected.version)
                    return redirected
                logger.warning("版本 %s/%s 已废弃（since %s），replaced_by=%s",
                               model_id, version,
                               record.deprecated_since, record.replaced_by)
            return record

        # 3. 版本别名重定向
        redirected = self._apply_diffraction(model_id, version)
        if redirected is not None:
            logger.info("版本衍射: %s/%s → %s/%s (VERSION_ALIAS_REDIRECT)",
                        model_id, version, model_id, redirected.version)
            return redirected

        # 4. 降级到默认版本
        default = self._get_default(model_id)
        if default is not None:
            logger.warning("版本 %s/%s 不存在，降级到默认版本 %s",
                           model_id, version, default.version)
            return default

        logger.error("模型 %s 完全不存在于注册表", model_id)
        return None

    def _get_default(self, model_id: str) -> Optional[VersionRecord]:
        """获取模型默认版本"""
        # 优先 default=true 且 active
        for (mid, ver), rec in self._records.items():
            if mid == model_id and rec.default and rec.status == "active":
                return rec
        # 降级：第一个 active
        for (mid, ver), rec in self._records.items():
            if mid == model_id and rec.status == "active":
                return rec
        return None

    def _apply_diffraction(self, model_id: str,
                           old_version: str) -> Optional[VersionRecord]:
        """应用版本衍射规则"""
        for rule in self._diffractions:
            if rule.model_id == model_id and rule.old_version == old_version:
                return self._records.get((model_id, rule.new_version))
        return None

    # ── 列举 ──

    def list_models(self) -> List[str]:
        """列出所有 model_id"""
        return sorted({mid for (mid, _) in self._records.keys()})

    def list_versions(self, model_id: str,
                      include_deprecated: bool = False) -> List[VersionRecord]:
        """列出指定模型的所有版本

        Args:
            model_id: 模型 ID
            include_deprecated: 是否包含已废弃版本
        """
        result = []
        for (mid, ver), rec in self._records.items():
            if mid != model_id:
                continue
            if not include_deprecated and rec.status == "deprecated":
                continue
            result.append(rec)
        return result

    def list_active_models_for_api(self) -> List[Dict[str, Any]]:
        """列举所有 active 模型版本（供 /api/brain/models 端点使用）

        返回格式：
        [{"model_id": "whole_brain", "version": "1.2",
          "label": "天道 v1.2", "default": true, "status": "active"}, ...]
        """
        result = []
        for (mid, ver), rec in self._records.items():
            if rec.status != "active":
                continue
            result.append({
                "model_id": mid,
                "version": ver,
                "label": rec.label,
                "default": rec.default,
                "status": rec.status,
                "description": rec.description,
            })
        return result

    # ── 注册（运行时动态注册，非配置驱动） ──

    def register(self, model_id: str, version: str,
                 record: Optional[VersionRecord] = None,
                 **kwargs) -> VersionRecord:
        """运行时注册版本记录

        Args:
            model_id: 模型 ID
            version: 版本号
            record: 完整 VersionRecord（可选，与 kwargs 二选一）
            **kwargs: VersionRecord 字段

        Returns:
            注册的 VersionRecord
        """
        if record is None:
            record = VersionRecord(model_id=model_id, version=version, **kwargs)
        self._records[(model_id, version)] = record
        logger.info("注册模型版本: %s/%s (status=%s)",
                    model_id, version, record.status)
        return record


__all__ = [
    "VersionRecord",
    "DiffractionRule",
    "ModelVersionRegistry",
]
