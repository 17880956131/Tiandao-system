# -*- coding: utf-8 -*-
"""
BaseConfigLoader - 通用配置加载基类

解决代码库中分散的 yaml.safe_load 配置加载模式（61 个文件）。

用法:
    class MyConfig(BaseConfigLoader):
        pass

    # your_config_name 为 routes.yaml 注册的配置名
    config = MyConfig(get_config_path(your_config_name))
    config["key"]  # 访问配置
    config.get("key", default)  # 带默认值访问
    config.reload()  # 重载配置
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, TypeVar, Union

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

logger = logging.getLogger(__name__)

T = TypeVar("T", bound="BaseConfigLoader")


class BaseConfigLoader:
    """
    通用 YAML 配置加载器

    属性:
        config: 已加载的配置字典
        config_path: 配置文件路径
        auto_reload: 每次访问时是否自动检查文件变更并重载
    """

    def __init__(
        self,
        config_path: Union[str, Path],
        defaults: Optional[Dict[str, Any]] = None,
        auto_reload: bool = False,
    ):
        self._config_path = Path(config_path)
        self._defaults = defaults or {}
        self._auto_reload = auto_reload
        self._data: Dict[str, Any] = {}
        self._mtime: float = 0.0
        self._loaded = False

        if yaml is None:
            logger.warning("PyYAML 未安装")
            self._data = dict(self._defaults)
        else:
            self.load()

    def load(self) -> Dict[str, Any]:
        """加载配置文件（带缓存和错误处理）"""
        if not yaml:
            return dict(self._defaults)

        if not self._config_path.exists():
            logger.debug("配置文件不存在: %s", self._config_path)
            self._data = dict(self._defaults)
            self._loaded = True
            return self._data

        try:
            mtime = os.path.getmtime(str(self._config_path))
            if self._loaded and mtime == self._mtime:
                return self._data

            with open(self._config_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}

            self._data = {
                **self._defaults,
                **(loaded if isinstance(loaded, dict) else {}),
            }
            self._mtime = mtime
            self._loaded = True
            logger.debug("配置已加载: %s (%d keys)", self._config_path, len(self._data))
            return self._data
        except Exception as e:
            logger.error("配置加载失败 %s: %s", self._config_path, e)
            self._data = dict(self._defaults)
            self._loaded = True
            return self._data

    def reload(self) -> Dict[str, Any]:
        """强制重新加载配置"""
        self._loaded = False
        return self.load()

    def _check_auto_reload(self) -> None:
        """自动检查文件变更"""
        if self._auto_reload and self._config_path.exists():
            mtime = os.path.getmtime(str(self._config_path))
            if mtime != self._mtime:
                self.reload()

    def get(
        self, key: str, default: Any = None, section: Optional[str] = None
    ) -> Any:
        """获取配置项"""
        self._check_auto_reload()
        if section:
            section_data = self._data.get(section, {})
            return section_data.get(key, default) if isinstance(section_data, dict) else default
        return self._data.get(key, default)

    def get_section(self, section: str) -> Dict[str, Any]:
        """获取整个配置节"""
        self._check_auto_reload()
        section_data = self._data.get(section, {})
        return section_data if isinstance(section_data, dict) else {}

    def get_data(self) -> Dict[str, Any]:
        """获取完整配置数据"""
        self._check_auto_reload()
        return dict(self._data)

    def __getitem__(self, key: str) -> Any:
        self._check_auto_reload()
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        self._check_auto_reload()
        return key in self._data

    def __len__(self) -> int:
        self._check_auto_reload()
        return len(self._data)

    def keys(self):
        self._check_auto_reload()
        return self._data.keys()

    @classmethod
    def from_directory(
        cls: type[T],
        config_dir: Union[str, Path],
        defaults: Optional[Dict[str, Any]] = None,
    ) -> T:
        """从目录加载多个 YAML 文件并合并"""
        from glob import glob

        config_dir = Path(config_dir)
        merged: Dict[str, Any] = {}

        yaml_files = sorted(config_dir.glob("*.yaml")) + sorted(
            config_dir.glob("*.yml")
        )
        for yf in yaml_files:
            try:
                with open(yf, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) if yaml else {}
                if isinstance(data, dict):
                    merged.update(data)
            except Exception as e:
                logger.debug("跳过 %s: %s", yf, e)

        instance = cls.__new__(cls)
        instance._config_path = Path(__file__)
        instance._defaults = defaults or {}
        instance._auto_reload = False
        instance._data = {**(defaults or {}), **merged}
        instance._mtime = 0.0
        instance._loaded = True
        return instance
