# -*- coding: utf-8 -*-
"""
统一注册中心包 - 提供统一的注册、查询和管理接口
"""

from .central_registry import CentralRegistry, central_registry, get_central_registry
from .dependency_manager import L3DependencyManager as DependencyManager
from .config_registrar import register_from_config, get_registration_order, validate_config

__all__ = [
    'CentralRegistry',
    'central_registry',
    'get_central_registry',
    'DependencyManager',
    'register_from_config',
    'get_registration_order',
    'validate_config',
]