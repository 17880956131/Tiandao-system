from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Dict, Any, Optional


logger = logging.getLogger(__name__)


class LifecycleManager(BaseModule):
    """专门管理对象生命周期"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.initialized_objects: Dict[str, Any] = {}

    def call_post_init(self, instance: Any, method_name: str,
                      args: Optional[Dict[str, Any]] = None):
        """调用后初始化方法"""
        method = getattr(instance, method_name, None)
        if not callable(method):
            return

        try:
            if args:
                method(**args)
            else:
                method()
            self.logger.debug(f"调用后初始化: {method_name}")
        except Exception as e:
            self.logger.warning(f"后初始化失败 {method_name}: {e}")

    def register_instance(self, key: str, instance: Any):
        """注册已初始化的实例"""
        self.initialized_objects[key] = instance

    def get_instance(self, key: str) -> Optional[Any]:
        """获取已注册的实例"""
        return self.initialized_objects.get(key)

    def cleanup(self):
        """清理资源"""
        for instance in self.initialized_objects.values():
            if hasattr(instance, 'cleanup'):
                try:
                    instance.cleanup()
                except Exception as e:
                    self.logger.warning(f"清理失败: {e}")

    def get_initialized_keys(self) -> list:
        """获取已初始化的键列表"""
        return list(self.initialized_objects.keys())

    def has_instance(self, key: str) -> bool:
        """检查实例是否已注册"""
        return key in self.initialized_objects
