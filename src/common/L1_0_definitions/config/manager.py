# -*- coding: utf-8 -*-
"""ConfigManager — 统一配置管理器

与 system/initializers.py 协同: 提供配置的加载、缓存、热重载能力。
通过 module_integration.yaml 的 init_priority=2 在启动序列中早期加载。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.strict_init import handle_init_error
logger = logging.getLogger("ConfigManager")

_CONFIG_CACHE: Dict[str, Any] = {}
_DEFAULT_CONFIG_DIR = "configs"


@dataclass
class ConfigEntry:
    name: str
    path: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    loaded_at: float = 0.0


class ConfigManager:
    def __init__(self, project_root: str = "."):
        self._root = Path(project_root)
        self._configs: Dict[str, ConfigEntry] = {}
        self._loaded = False

    def load_all(self, config_dir: str = None) -> int:
        cfg_dir = self._root / (config_dir or _DEFAULT_CONFIG_DIR)
        if not cfg_dir.exists():
            return 0

        priority_files = [
            "module_integration.yaml",
            "plugins.yaml",
            "module_registry.yaml",
            "weight_registry.yaml",
            "dependency_registry.yaml",
        ]
        count = 0
        for fname in priority_files:
            fpath = cfg_dir / fname
            if fname == "module_registry.yaml":
                # 切片目录优先，单文件回退（Phase 10-补丁17）
                reg_dir = cfg_dir / "module_registry"
                if reg_dir.is_dir():
                    modules = []
                    for sf in sorted(reg_dir.rglob("[0-9]*.yaml")):
                        try:
                            import yaml
                            with open(sf, "r", encoding="utf-8") as f:
                                d = yaml.safe_load(f) or {}
                            modules.extend(d.get("modules", []) or [])
                        except Exception as e:  # noqa: BLE001
                            handle_init_error("config_manager", e, logger=logger)
                            continue
                    self._configs[fname] = ConfigEntry(
                        name=fname, path=str(reg_dir),
                        data={"modules": modules, "_meta": {"sharded": True}})
                    count += 1
                    continue
                # 单文件回退：走通用分支
            if not fpath.exists():
                # P327: 配置可能已迁入子目录，回退到路由表定位（路由不可用则维持原路径）
                try:
                    from common.L3_0_base.config.config_router import get_config_path
                    routed = get_config_path(Path(fname).stem, required=False)
                    if routed:
                        fpath = Path(routed)
                except Exception as e:  # noqa: BLE001
                    handle_init_error("config_manager", e, logger=logger)
                    logger.debug("load_all 操作失败: %s", e)
            if fpath.exists():
                try:
                    import yaml
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f) or {}
                    self._configs[fname] = ConfigEntry(
                        name=fname, path=str(fpath), data=data)
                    count += 1
                except Exception as e:  # noqa: BLE001
                    handle_init_error("config_manager", e, logger=logger)
                    logger.debug("配置文件加载失败 %s: %s", fname,
                                  str(e)[:60])

        for fpath in sorted(cfg_dir.glob("*.yaml")):
            fname = fpath.name
            if fname in self._configs:
                continue
            try:
                import yaml
                with open(fpath, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                self._configs[fname] = ConfigEntry(
                    name=fname, path=str(fpath), data=data)
                count += 1
            except Exception as e:  # noqa: BLE001
                handle_init_error("config_manager", e, logger=logger)
                logger.debug("load_all 操作失败: %s", e)

        self._loaded = True
        return count

    def get(self, config_name: str) -> Optional[Dict[str, Any]]:
        if not self._loaded:
            self.load_all()
        entry = self._configs.get(config_name)
        if entry is None:
            fname = config_name if config_name.endswith(
                ".yaml") else config_name + ".yaml"
            entry = self._configs.get(fname)
        if entry is None:
            entry = self._load_via_router(config_name)
        return entry.data if entry else None

    def _load_via_router(self, config_name: str) -> Optional[ConfigEntry]:
        """P327 路由回退：配置可能已迁入子目录，按名称向路由表定位实际路径。

        仅在顶层 glob 未命中时触发（严格追加，不改变既有命中行为）；
        路由不可用或文件缺失 → 返回 None（L8 降级，维持原语义）。
        """
        try:
            from common.L3_0_base.config.config_router import get_config_path
            key = config_name[:-5] if config_name.endswith(".yaml") else config_name
            routed = get_config_path(key, required=False)
            if not routed:
                return None
            fpath = Path(routed)
            if not fpath.exists():
                return None
            import yaml
            with open(fpath, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            entry = ConfigEntry(name=config_name, path=str(fpath), data=data)
            self._configs[config_name] = entry
            return entry
        except Exception:  # noqa: BLE001 — L8
            return None

    def get_value(self, config_name: str, key: str,
                   default: Any = None) -> Any:
        data = self.get(config_name)
        if data is None:
            return default
        keys = key.split(".")
        val = data
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                return default
            if val is None:
                return default
        return val

    def reload(self, config_name: str = None) -> int:
        count = 0
        if config_name:
            fpath = self._root / _DEFAULT_CONFIG_DIR / config_name
            if fpath.exists():
                try:
                    import yaml
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f) or {}
                    self._configs[config_name] = ConfigEntry(
                        name=config_name, path=str(fpath), data=data)
                    count = 1
                except Exception as e:  # noqa: BLE001
                    handle_init_error("config_manager", e, logger=logger)
                    logger.debug("reload 操作失败: %s", e)
        else:
            self._configs.clear()
            count = self.load_all()
        return count

    def list_configs(self) -> List[str]:
        return sorted(self._configs.keys())

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def to_dict(self) -> Dict[str, Any]:
        return {
            name: entry.data for name, entry in self._configs.items()}


def get_config(config_name: str = None,
                project_root: str = ".") -> Optional[Any]:
    """便捷函数: 获取配置内容"""
    if config_name in _CONFIG_CACHE:
        return _CONFIG_CACHE[config_name]

    mgr = ConfigManager(project_root)
    if not mgr.is_loaded:
        mgr.load_all()

    if config_name is None:
        result = mgr.to_dict()
    else:
        result = mgr.get(config_name)

    _CONFIG_CACHE[config_name or "__all__"] = result
    return result


__all__ = ["ConfigManager", "ConfigEntry", "get_config"]
