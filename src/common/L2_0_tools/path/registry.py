# -*- coding: utf-8 -*-
"""路径注册表 — A类接线型（配置驱动注册）

接线元数据来源: configs/common/path/path_registry.yaml
执行逻辑: common.L2_0_tools.path.registry.PathRegistry

A类降解记录：
  - 2026-07-15: 标记为配置驱动注册，接线逻辑已配置化
"""

import os
import logging
import yaml
from pathlib import Path
from typing import Dict, Optional


from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L1_0_definitions.strict_init import handle_init_error
_logger = logging.getLogger(__name__)
def _resolve_project_root() -> Path:
    try:
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        return PROJECT_ROOT
    except ImportError:
        return Path(__file__).resolve().parents[4]


class PathRegistry(ToolBase):
    """路径注册表 — 从 path_registry.yaml 权威配置加载"""

    def __init__(self, base_dir: Optional[str] = None):
        self.logger = logging.getLogger('PathRegistry')
        self.base_dir = Path(base_dir) if base_dir else _resolve_project_root()
        self._paths: Dict[str, Path] = {}
        self._load_from_yaml()

    def _load_from_yaml(self):
        """从 configs/common/path/path_registry.yaml 加载路径"""
        config_file = self.base_dir / "configs" / "path_registry.yaml"  # P327 降级用当前路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("path_registry", required=False)
            if _routed and Path(_routed).exists():
                config_file = Path(_routed)
        except Exception as e:  # noqa: BLE001
            handle_init_error("path_registry_router", e, logger=_logger)
            _logger.debug("_load_from_yaml 操作失败: %s", e)
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            paths_data = data.get("paths", {})
            for key, entry in paths_data.items():
                if isinstance(entry, dict) and "path" in entry:
                    self._paths[key] = self.base_dir / entry["path"]
                elif isinstance(entry, str):
                    self._paths[key] = self.base_dir / entry
        except FileNotFoundError:
            self.logger.warning("path_registry.yaml 未找到，使用空注册表")
        except Exception as e:  # noqa: BLE001
            handle_init_error("path_registry_yaml", e, logger=self.logger)
            self.logger.warning("加载 path_registry.yaml 失败: %s", e)

    def register(self, key: str, path: str) -> bool:
        full_path = Path(path)
        if not full_path.is_absolute():
            full_path = self.base_dir / path
        self._paths[key] = full_path
        return True

    def resolve(self, key: str) -> Optional[Path]:
        return self._paths.get(key)

    def list_all(self) -> Dict[str, Path]:
        return dict(self._paths)
