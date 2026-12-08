# -*- coding: utf-8 -*-
"""
BaseComponentRegistry - 组件注册表基类

提供组件的注册、获取和懒加载功能。
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, List, Optional, Type

from .base_component import BaseComponent

logger = logging.getLogger(__name__)


class BaseComponentRegistry:
    def __init__(self):
        self._registry: Dict[str, Type[BaseComponent]] = {}
        self._lazy_providers: Dict[str, Callable[[], Optional[Type[BaseComponent]]]] = {}
        self._initialized = False

    def register(self, name: str,
                 component_class: Type[BaseComponent]) -> None:
        if name in self._registry:
            logger.warning("组件已注册，将被覆盖: %s", name)
        self._registry[name] = component_class

    def register_lazy(self, name: str,
                      provider: Callable[[], Optional[Type[BaseComponent]]]) -> None:
        self._lazy_providers[name] = provider

    def register_lazy_import(self, name: str,
                             module_path: str,
                             class_name: str) -> None:
        def provider() -> Optional[Type[BaseComponent]]:
            try:
                module = importlib.import_module(module_path)
                cls = getattr(module, class_name, None)
                if cls is not None and issubclass(cls, BaseComponent):
                    return cls
                logger.warning("类 %s 不是 BaseComponent 的子类", class_name)
                return None
            except ImportError as e:
                logger.warning("模块导入失败 %s: %s", module_path, e)
                return None

        self.register_lazy(name, provider)

    def get(self, name: str) -> Optional[Type[BaseComponent]]:
        if name in self._registry:
            return self._registry[name]

        if name in self._lazy_providers:
            provider = self._lazy_providers.pop(name)
            component_class = provider()
            if component_class is not None:
                self._registry[name] = component_class
                return component_class

        return None

    def create(self, name: str, config: Dict[str, Any] = None,
               **kwargs) -> Optional[BaseComponent]:
        component_class = self.get(name)
        if component_class is None:
            return None
        return component_class(config=config, **kwargs)

    def list(self) -> List[str]:
        all_names = set(self._registry.keys()) | set(self._lazy_providers.keys())
        return sorted(all_names)

    def is_registered(self, name: str) -> bool:
        return name in self._registry or name in self._lazy_providers

    def clear(self) -> None:
        self._registry.clear()
        self._lazy_providers.clear()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._initialize_registry()
        self._initialized = True

    def _initialize_registry(self) -> None:
        pass

    def get_registered_count(self) -> int:
        return len(self._registry) + len(self._lazy_providers)
