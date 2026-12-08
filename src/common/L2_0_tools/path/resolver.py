from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
# -*- coding: utf-8 -*-

import os
import yaml
import logging
from typing import Dict, Any, Optional, Union
from pathlib import Path
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .constants import PATH_REGISTRY_FILE, OUTPUT_DIR
inject_locals(globals(), "core.path_constants", "PATH_REGISTRY_FILE", "OUTPUT_DIR")

logger = logging.getLogger(__name__)


class PathResolver(ToolBase):
    def __init__(self):
        self.path_registry: Dict[str, Path] = {}
        self.aliases: Dict[str, str] = {}
        self.logger = logger
    
    def load_path_registry(self, config_path: Optional[Union[str, Path]] = None) -> bool:
        if config_path is None:
            config_path = PATH_REGISTRY_FILE
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if 'paths' in config:
                for key, path_info in config['paths'].items():
                    if isinstance(path_info, dict):
                        path_str = path_info.get('path', '')
                    else:
                        path_str = str(path_info)
                    
                    path_str = os.path.expandvars(path_str)
                    path_str = os.path.expanduser(path_str)
                    self.path_registry[key] = Path(path_str)
            
            if 'aliases' in config:
                self.aliases.update(config['aliases'])
            
            self.logger.info(f"路径注册表加载成功，共 {len(self.path_registry)} 条路径")
            return True
        except Exception as e:
            self.logger.error(f"加载路径注册表失败: {e}")
            return False
    
    def get_path(self, path_id: str) -> Optional[Path]:
        if path_id in self.aliases:
            path_id = self.aliases[path_id]
        
        path = self.path_registry.get(path_id)
        if path is None:
            self.logger.warning(f"路径未找到: {path_id}")
            return None
        
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def resolve(self, path_id: str, *subpaths: str) -> Optional[Path]:
        base_path = self.get_path(path_id)
        if base_path is None:
            return None
        return base_path.joinpath(*subpaths)
    
    def register_path(self, path_id: str, path: Union[str, Path]):
        self.path_registry[path_id] = Path(path)
        self.logger.info(f"路径注册成功: {path_id} -> {path}")
    
    def get_config_path(self) -> Path:
        return self.get_path('config_root') or Path('configs')
    
    def get_data_path(self) -> Path:
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        return self.get_path('data_root') or (PROJECT_ROOT / 'data')
    
    def get_logs_path(self) -> Path:
        return self.get_path('logs_root') or Path('logs')
    
    def get_output_path(self) -> Path:
        return self.get_path('output_root') or OUTPUT_DIR
    
    def get_models_path(self) -> Path:
        return self.get_path('models_root') or Path('models')
    
    def get_backups_path(self) -> Path:
        return self.get_path('backups_root') or Path('backups')
    
    def validate_path(self, path: Union[str, Path]) -> bool:
        path = Path(path)
        try:
            path.resolve()
            return True
        except Exception as e:
            self.logger.error(f"路径验证失败: {path}, 错误: {e}")
            return False


class PathInjector(ToolBase):
    def __init__(self, resolver: Optional[PathResolver] = None):
        self.resolver = resolver or PathResolver()
        self.injected_paths: Dict[str, Path] = {}
    
    def inject(self, path_id: str, target_dict: Dict[str, Any], key: Optional[str] = None):
        path = self.resolver.get_path(path_id)
        if path is not None:
            inject_key = key or path_id
            target_dict[inject_key] = str(path)
            self.injected_paths[inject_key] = path
    
    def inject_all(self, path_ids: list, target_dict: Dict[str, Any]):
        for path_id in path_ids:
            self.inject(path_id, target_dict)


_global_resolver = None


def get_resolver() -> PathResolver:
    global _global_resolver
    if _global_resolver is None:
        _global_resolver = PathResolver()
        _global_resolver.load_path_registry()
    return _global_resolver


def resolve_path(path_id: str, *subpaths: str) -> Optional[Path]:
    return get_resolver().resolve(path_id, *subpaths)


def get_configs_path(filename: str) -> Path:
    """获取配置文件路径（简化接口）"""
    return get_resolver().get_config_path() / filename


__all__ = [
    "PathResolver",
    "PathInjector",
    "get_resolver",
    "resolve_path",
    "get_configs_path"
]