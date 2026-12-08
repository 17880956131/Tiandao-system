# -*- coding: utf-8 -*-
"""
统一注册中心 - 聚合所有注册中心，提供统一的注册、查询和管理接口
"""

import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Type

logger = logging.getLogger(__name__)


class CentralRegistry:
    """统一注册中心 - 聚合所有注册中心"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, '_initialized') and self._initialized:
            return

        self._services: Dict[str, Callable[[], Any]] = {}
        self._tools: Dict[str, Any] = {}
        self._components: Dict[str, Type] = {}
        self._models: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._initialized = True

    def register_service(self, name: str, provider: Callable[[], Any]):
        """注册服务

        Args:
            name: 服务名称
            provider: 服务提供者函数（懒加载）
        """
        with self._lock:
            if name in self._services:
                logger.warning("服务已存在，将被覆盖: %s", name)
            self._services[name] = provider
            logger.info("注册服务: %s", name)

    def register_tool(self, tool: Any):
        """注册工具

        Args:
            tool: 工具实例（应包含 metadata.name 属性）
        """
        with self._lock:
            name = getattr(tool, 'metadata', None)
            if name:
                name = getattr(name, 'name', str(tool))
            else:
                name = str(tool)

            if name in self._tools:
                logger.warning("工具已存在，将被覆盖: %s", name)
            self._tools[name] = tool
            logger.info("注册工具: %s", name)

    def register_component(self, name: str, component_class: Type):
        """注册组件

        Args:
            name: 组件名称
            component_class: 组件类
        """
        with self._lock:
            existing = self._components.get(name)
            if existing is not None:
                if existing is component_class:
                    logger.debug("组件重复注册（同类，忽略）: %s", name)
                    return
                logger.warning(
                    "组件已存在，将被覆盖: %s (%s -> %s)",
                    name, existing.__name__, component_class.__name__
                )
            self._components[name] = component_class
            logger.info("注册组件: %s -> %s", name, component_class.__name__)

    def register_model(self, model_class: Type, model_type: str, metadata: Dict = None):
        """注册模型

        Args:
            model_class: 模型类
            model_type: 模型类型标识
            metadata: 模型元数据
        """
        with self._lock:
            if model_type in self._models:
                existing = self._models[model_type]
                if existing.get('class') is model_class:
                    # [P494] 幂等：同名同 class 重复注册（多源重复注册 mlp/rnn 噪音）
                    # → 跳过覆盖，消除"模型已存在，将被覆盖"warning（写了≠接上反向：多源重复注册）
                    return
                logger.warning("模型已存在，将被覆盖: %s", model_type)
            self._models[model_type] = {
                'class': model_class,
                'metadata': metadata or {}
            }
            logger.info("注册模型: %s -> %s", model_type, model_class.__name__)

    def get_service(self, name: str) -> Optional[Any]:
        """获取服务

        Args:
            name: 服务名称

        Returns:
            服务实例，如果未注册则返回 None
        """
        provider = self._services.get(name)
        if provider is None:
            return None
        try:
            return provider()
        except Exception as e:
            logger.error("获取服务失败: %s, 错误: %s", name, e)
            return None

    def get_tool(self, name: str) -> Optional[Any]:
        """获取工具

        Args:
            name: 工具名称

        Returns:
            工具实例，如果未注册则返回 None
        """
        return self._tools.get(name)

    def get_component(self, name: str) -> Optional[Type]:
        """获取组件

        Args:
            name: 组件名称

        Returns:
            组件类，如果未注册则返回 None
        """
        return self._components.get(name)

    def get_model(self, model_type: str) -> Optional[Type]:
        """获取模型

        Args:
            model_type: 模型类型标识

        Returns:
            模型类，如果未注册则返回 None
        """
        entry = self._models.get(model_type)
        return entry['class'] if entry else None

    def get_model_metadata(self, model_type: str) -> Optional[Dict]:
        """获取模型元数据

        Args:
            model_type: 模型类型标识

        Returns:
            模型元数据，如果未注册则返回 None
        """
        entry = self._models.get(model_type)
        return entry['metadata'] if entry else None

    def unregister_service(self, name: str) -> bool:
        """注销服务

        Args:
            name: 服务名称

        Returns:
            是否注销成功
        """
        with self._lock:
            if name in self._services:
                del self._services[name]
                logger.info("注销服务: %s", name)
                return True
            return False

    def unregister_tool(self, name: str) -> bool:
        """注销工具

        Args:
            name: 工具名称

        Returns:
            是否注销成功
        """
        with self._lock:
            if name in self._tools:
                del self._tools[name]
                logger.info("注销工具: %s", name)
                return True
            return False

    def unregister_component(self, name: str) -> bool:
        """注销组件

        Args:
            name: 组件名称

        Returns:
            是否注销成功
        """
        with self._lock:
            if name in self._components:
                del self._components[name]
                logger.info("注销组件: %s", name)
                return True
            return False

    def unregister_model(self, model_type: str) -> bool:
        """注销模型

        Args:
            model_type: 模型类型标识

        Returns:
            是否注销成功
        """
        with self._lock:
            if model_type in self._models:
                del self._models[model_type]
                logger.info("注销模型: %s", model_type)
                return True
            return False

    def has_service(self, name: str) -> bool:
        """检查服务是否已注册

        Args:
            name: 服务名称

        Returns:
            是否已注册
        """
        return name in self._services

    def has_tool(self, name: str) -> bool:
        """检查工具是否已注册

        Args:
            name: 工具名称

        Returns:
            是否已注册
        """
        return name in self._tools

    def has_component(self, name: str) -> bool:
        """检查组件是否已注册

        Args:
            name: 组件名称

        Returns:
            是否已注册
        """
        return name in self._components

    def has_model(self, model_type: str) -> bool:
        """检查模型是否已注册

        Args:
            model_type: 模型类型标识

        Returns:
            是否已注册
        """
        return model_type in self._models

    def list_all(self) -> Dict[str, List[str]]:
        """列出所有已注册的组件

        Returns:
            各类组件名称列表
        """
        with self._lock:
            return {
                'services': list(self._services.keys()),
                'tools': list(self._tools.keys()),
                'components': list(self._components.keys()),
                'models': list(self._models.keys())
            }

    def get_stats(self) -> Dict[str, int]:
        """获取注册统计信息

        Returns:
            统计信息字典
        """
        with self._lock:
            return {
                'total_services': len(self._services),
                'total_tools': len(self._tools),
                'total_components': len(self._components),
                'total_models': len(self._models)
            }

    def clear_all(self):
        """清空所有注册"""
        with self._lock:
            self._services.clear()
            self._tools.clear()
            self._components.clear()
            self._models.clear()
            logger.info("已清空所有注册")

    def create_model_instance(self, model_type: str, config: Dict = None) -> Optional[Any]:
        """创建模型实例

        Args:
            model_type: 模型类型标识
            config: 模型配置

        Returns:
            模型实例，如果未注册或创建失败则返回 None
        """
        model_class = self.get_model(model_type)
        if model_class is None:
            logger.error("模型未注册: %s", model_type)
            return None

        try:
            model = model_class()
            if hasattr(model, 'set_config') and config:
                model.set_config(config)
            if hasattr(model, 'initialize'):
                model.initialize(config)
            logger.info("创建模型实例: %s", model_type)
            return model
        except Exception as e:
            logger.error("创建模型实例失败: %s, 错误: %s", model_type, e)
            return None

    def create_component_instance(self, name: str, config: Dict = None, **kwargs) -> Optional[Any]:
        """创建组件实例

        Args:
            name: 组件名称
            config: 组件配置
            **kwargs: 额外参数

        Returns:
            组件实例，如果未注册或创建失败则返回 None
        """
        component_class = self.get_component(name)
        if component_class is None:
            logger.error("组件未注册: %s", name)
            return None

        try:
            if config is not None:
                instance = component_class(config=config, **kwargs)
            else:
                instance = component_class(**kwargs)
            logger.info("创建组件实例: %s", name)
            return instance
        except Exception as e:
            logger.error("创建组件实例失败: %s, 错误: %s", name, e)
            return None


central_registry = CentralRegistry()


def get_central_registry() -> CentralRegistry:
    """获取全局统一注册中心实例"""
    return central_registry