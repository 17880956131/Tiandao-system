# -*- coding: utf-8 -*-
"""Base Service Registry - 通用服务注册基类 — A类接线型（配置驱动注册）

接线元数据来源: 子类 _get_providers() 声明式注册表
执行逻辑: common.L3_0_base.base.service.registry.BaseServiceRegistry

A类降解记录：
  - 2026-07-15: 标记为配置驱动注册，接线逻辑已配置化
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class BaseServiceRegistry:
    """
    通用服务注册基类

    属性:
        _providers: {服务名: 提供者函数}
        _service_locator_module: service_locator 所在模块（默认 foundation.service_locator）
    """

    def __init__(
        self,
        service_locator_module: str = "common.L3_0_base.service_locator",
    ):
        self._providers: Dict[str, Callable[[], Any]] = {}
        self._service_locator_module = service_locator_module
        self._initialized = False

    def _get_providers(self) -> Dict[str, Callable[[], Any]]:
        """子类重写：返回 {服务名: 提供者函数} 字典"""
        raise NotImplementedError

    @staticmethod
    def _lazy_import(
        module_path: str,
        export_names: List[str],
        alias_map: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        容错懒加载：从模块导入指定符号

        Args:
            module_path: 模块路径（如 "systems.tiandao.L5_2_services.orchestrators.search_intent_router"）
            export_names: 要导入的符号列表
            alias_map: 别名映射 {别名: 真实符号名}

        Returns:
            {符号名: 对象} 字典，失败时返回空dict
        """
        try:
            module = importlib.import_module(module_path)
            result = {}
            alias_map = alias_map or {}
            for name in export_names:
                real_name = alias_map.get(name, name)
                if hasattr(module, real_name):
                    result[name] = getattr(module, real_name)
                else:
                    logger.debug(
                        "模块 %s 中缺少符号 %s", module_path, real_name
                    )
            return result
        except ImportError as e:
            logger.warning("模块 %s 导入失败: %s", module_path, e)
            return {}

    @staticmethod
    def _lazy_import_class(
        module_path: str,
        class_name: str,
    ) -> Optional[Any]:
        """
        容错懒加载：从模块导入单个类

        Args:
            module_path: 模块路径
            class_name: 类名

        Returns:
            类对象或 None
        """
        try:
            module = importlib.import_module(module_path)
            return getattr(module, class_name, None)
        except ImportError as e:
            logger.warning("模块 %s 导入失败: %s", module_path, e)
            return None

    def _initialize_providers(self) -> None:
        """初始化提供者字典（子类可重写，默认调用 _get_providers）"""
        if self._initialized:
            return
        self._providers = self._get_providers()
        self._initialized = True

    def register_all(
        self,
        providers: Optional[Dict[str, Callable[[], Any]]] = None,
        system_provider: Optional[Callable[[], Any]] = None,
    ) -> int:
        """
        注册所有服务到 service_locator

        Args:
            providers: 服务提供者字典（None则使用 _get_providers 返回的）
            system_provider: 系统提供者函数

        Returns:
            注册的服务数量
        """
        try:
            from common.L3_0_base.base.service.service_locator import (
                register_service,
                set_system_provider,
            )
        except ImportError as e:
            logger.warning("service_locator 不可用: %s", e)
            return 0

        if providers is None:
            self._initialize_providers()
            providers = self._providers

        if system_provider is not None:
            set_system_provider(system_provider)

        for name, provider in providers.items():
            register_service(name, provider)

        return len(providers)

    def get_registered_count(self) -> int:
        """获取已注册的提供者数量"""
        self._initialize_providers()
        return len(self._providers)
