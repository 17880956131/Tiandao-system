# -*- coding: utf-8 -*-
"""模型注册模块"""

from .model_registry import (
    register_models,
    register_models_from_config,
    get_registered_model_types,
    is_model_registered,
    get_model_info,
    get_all_model_info,
    _register_models_fallback
)

__all__ = [
    'register_models',
    'register_models_from_config',
    'get_registered_model_types',
    'is_model_registered',
    'get_model_info',
    'get_all_model_info'
]
