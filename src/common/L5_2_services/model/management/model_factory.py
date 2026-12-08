# -*- coding: utf-8 -*-
"""模型工厂 — 模型注册与创建"""

from typing import Dict, Any, Callable, Optional, Union

_registered_models: Dict[str, type] = {}


def register_model(name_or_cls=None, cls=None):
    """注册模型 — 支持装饰器 @register_model('name') 和直接调用 register_model('name', cls)"""
    # 直接调用: register_model('transformer', Transformer)
    if isinstance(name_or_cls, str) and cls is not None:
        _registered_models[name_or_cls] = cls
        return cls
    # 无参装饰器: @register_model 或 @register_model()
    if name_or_cls is None or isinstance(name_or_cls, str):
        def decorator(c):
            key = name_or_cls if isinstance(name_or_cls, str) else c.__name__
            _registered_models[key] = c
            return c
        return decorator
    # 单参装饰器: @register_model 直接作用于类
    key = name_or_cls.__name__
    _registered_models[key] = name_or_cls
    return name_or_cls


def create_model(model_name: str, **config) -> Any:
    """创建已注册的模型实例"""
    if model_name in _registered_models:
        return _registered_models[model_name](**config)
    raise ValueError(f"未注册的模型: {model_name}")


def list_models() -> Dict[str, type]:
    """列出所有已注册的模型"""
    return dict(_registered_models)
