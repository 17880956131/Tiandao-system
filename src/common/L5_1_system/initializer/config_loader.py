from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


logger = logging.getLogger(__name__)


def _resolve_integration_config_path() -> str:
    """P327 批次34：优先用路由定位集成主配置（打包迁移到 configs/integration/）；
    路由不可用则回退到原相对路径（降级，兼容旧布局）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("module_integration", required=False)
        if routed:
            return str(routed)
    except Exception as e:
        logger.warning("_resolve_integration_config_path 操作失败: %s", e)
    return "configs/systems/integration/module_integration.yaml"


@dataclass
class ConfigError(Exception):
    """配置错误"""
    message: str
    context: Optional[str] = None

    def __str__(self):
        if self.context:
            return f"配置错误 [{self.context}]: {self.message}"
        return f"配置错误: {self.message}"


class L5SystemConfigLoader(BaseModule):
    """专门负责配置文件的加载和解析"""

    _CONFIG_PATH = _resolve_integration_config_path()
    _MOUNT_CONFIG_PATH = "configs/model/layers/layer6_runtime/_system_mount.yaml"

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or self._CONFIG_PATH
        self._config_cache: Optional[Dict[str, Any]] = None
        self._mount_config_cache: Optional[List[Dict[str, Any]]] = None

    def load_config(self) -> Dict[str, Any]:
        """加载并验证配置文件"""
        if self._config_cache is not None:
            return self._config_cache

        config = self._read_yaml_file()
        self._validate_config_structure(config)
        self._config_cache = config
        return config

    def get_module_configs(self) -> Dict[str, Dict[str, Any]]:
        """获取所有模块配置"""
        config = self.load_config()
        return config.get("modules", {})

    def get_init_order(self) -> List[str]:
        """获取初始化顺序"""
        config = self.load_config()
        return config.get("init_order", [])

    def _read_yaml_file(self) -> Dict[str, Any]:
        """读取 YAML 文件"""
        try:
            import yaml
            path = Path(self.config_path)
            if not path.exists():
                raise ConfigError(f"配置文件不存在: {self.config_path}")
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except ConfigError:
            raise
        except Exception as e:
            raise ConfigError(f"配置文件解析失败: {e}")

    def _validate_config_structure(self, config: Dict[str, Any]):
        """验证配置结构"""
        required_keys = ["modules", "init_order"]
        missing_keys = [key for key in required_keys if key not in config]
        if missing_keys:
            raise ConfigError(f"配置缺少必需字段: {', '.join(missing_keys)}")

    def clear_cache(self):
        """清除配置缓存"""
        self._config_cache = None
        self._mount_config_cache = None

    def get_mount_config(self) -> List[Dict[str, Any]]:
        """获取系统挂载配置"""
        if self._mount_config_cache is not None:
            return self._mount_config_cache
        
        try:
            import yaml
            path = Path(self._MOUNT_CONFIG_PATH)
            if path.exists():
                cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                self._mount_config_cache = cfg.get("system_mount", {}).get("stages", [])
            else:
                self._mount_config_cache = []
        except Exception:
            self._mount_config_cache = []
        
        return self._mount_config_cache

    def reload(self) -> Dict[str, Any]:
        """重新加载配置"""
        self.clear_cache()
        return self.load_config()


# [阶段5 修复] 兼容别名 — __init__.py 导入 ConfigLoader,
# 实际类名为 L5SystemConfigLoader,添加别名保持兼容
ConfigLoader = L5SystemConfigLoader
