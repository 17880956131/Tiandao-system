# -*- coding: utf-8 -*-
"""模型路由模块"""

from .model_router import (
    ModelRouterTaskType,
    ModelRouter,
    TaskDispatcher,
    route_task,
    dispatch_task,
    get_model_router
)

__all__ = [
    'ModelRouterTaskType',
    'ModelRouter',
    'TaskDispatcher',
    'route_task',
    'dispatch_task',
    'get_model_router'
]
