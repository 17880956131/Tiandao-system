# -*- coding: utf-8 -*-
"""配置驱动的模块加载器 — 从 module_integration.yaml 真实加载模块

解决 module_registry 的 231 个注册与实际加载之间的断层:
  之前: 模块通过硬编码 from X import Y 加载
  现在: ModuleLoader.load_from_config() 按 YAML 拓扑自动加载

参考规则 E: 配置驱动加载
"""

from __future__ import annotations

import importlib
import logging
from common.L1_0_definitions.brand import get_logger
import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

from common.L3_0_base import BaseModule

logger = get_logger("module_registry_loader")


class ModuleLoader(BaseModule):
    """配置驱动的模块加载器

    用法:
        from common.L3_0_base.config.config_router import get_config_path
        loader = ModuleLoader()
        loader.load_config(get_config_path("module_integration"))
        modules = loader.load_enabled_modules()
        for name, instance in modules.items():
            print(f"Loaded: {name}")
    """

    def __init__(self):
        super().__init__()
        self._config: Dict[str, Any] = {}
        self._loaded_modules: Dict[str, Any] = {}
        self._load_errors: Dict[str, str] = {}
        self._dependency_graph: Dict[str, List[str]] = {}

    def load_config(self, config_path: str) -> int:
        """加载 YAML 配置文件"""
        if not os.path.exists(config_path):
            logger.warning("Config file not found: %s", config_path)
            return 0

        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f) or {}

        modules = self._config.get('modules', {})
        count = len(modules) if isinstance(modules, dict) else len(modules)
        logger.info("Loaded config: %d modules from %s", count, config_path)
        return count

    def load_enabled_modules(self) -> Dict[str, Any]:
        """加载所有 enabled=True 的模块"""
        modules_def = self._config.get('modules', {})
        if not isinstance(modules_def, dict):
            return {}

        for name, cfg in modules_def.items():
            if not isinstance(cfg, dict):
                continue
            if not cfg.get('enabled', True):
                continue

            try:
                self._load_module(name, cfg)
            except Exception as e:
                self._load_errors[name] = str(e)
                logger.error("Failed to load %s: %s", name, e)

        return self._loaded_modules

    def _load_module(self, name: str, cfg: Dict[str, Any]) -> Any:
        python_path = cfg.get('python_path', '')
        if not python_path:
            return None

        if name in self._loaded_modules:
            return self._loaded_modules[name]

        deps = cfg.get('dependencies', [])
        if isinstance(deps, list):
            for dep in deps:
                if dep not in self._loaded_modules:
                    dep_cfg = self._config.get('modules', {}).get(dep, {})
                    if dep_cfg:
                        self._load_module(dep, dep_cfg)

        mod = importlib.import_module(python_path)

        exports = cfg.get('exports', [])
        if exports:
            instance = getattr(mod, exports[0], None)
            if instance is None:
                instance = getattr(mod, exports[0] + '()', mod)
        else:
            instance = mod

        self._loaded_modules[name] = instance
        logger.debug("Loaded: %s → %s", name, python_path)
        return instance

    def get_load_report(self) -> Dict[str, Any]:
        return {
            "loaded": len(self._loaded_modules),
            "errors": len(self._load_errors),
            "error_details": dict(self._load_errors),
            "modules": list(self._loaded_modules.keys()),
        }

    def get_module(self, name: str) -> Optional[Any]:
        return self._loaded_modules.get(name)

    def unload_module(self, name: str) -> bool:
        if name in self._loaded_modules:
            del self._loaded_modules[name]
            return True
        return False
