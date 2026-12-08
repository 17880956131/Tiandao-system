# -*- coding: utf-8 -*-
"""
模型基础模块
"""

from .model import BaseModel, BaseGenerativeModel, BaseEncoderModel
from .model_interface import (
    IModel, IWorldModel, ICognitiveModel, INeuralModel,
    ISpikingNeuralNetwork, ITransformerModel, IVisionModel,
    IAudioModel, IMemoryModel, IKnowledgeGraph
)
from .model_factory import (
    ModelRegistry, ModelFactory, ModelManager,
    get_model_manager, create_model, get_model, register_model
)
from .registry.model_registry import (
    register_models, get_registered_model_types,
    is_model_registered, get_model_info, get_all_model_info,
    register_models_from_config
)
from .config.model_config import (
    load_model_config, get_model_config, get_routing_config,
    get_integration_config, get_models_by_type
)
from .routing.model_router import (
    ModelRouterTaskType, ModelRouter, TaskDispatcher,
    route_task, dispatch_task
)
from .parameter_manager import AdvancedParameterManager as ParameterManager
from .model_config_manager import (
    ModelConfig, ModelConfigManager,
    get_config_manager,
    get_model_default_config, get_model_architecture
)
from .dimension_manager import (
    DimensionManager, DimensionConfig,
    HardwareProfile, DimensionTaskType,
    get_dimension_manager
)

__all__ = [
    # 抽象基类
    'BaseModel', 'BaseGenerativeModel', 'BaseEncoderModel',
    # 接口
    'IModel', 'IWorldModel', 'ICognitiveModel', 'INeuralModel',
    'ISpikingNeuralNetwork', 'ITransformerModel', 'IVisionModel',
    'IAudioModel', 'IMemoryModel', 'IKnowledgeGraph',
    # 工厂和管理器
    'ModelRegistry', 'ModelFactory', 'ModelManager',
    'get_model_manager', 'create_model', 'get_model',
    # 注册函数
    'register_model', 'register_models', 'get_registered_model_types',
    'is_model_registered', 'get_model_info', 'get_all_model_info',
    'register_models_from_config',
    # 配置加载函数
    'load_model_config', 'get_model_config', 'get_routing_config',
    'get_integration_config', 'get_models_by_type',
    # 路由和调度
    'ModelRouterTaskType', 'ModelRouter', 'TaskDispatcher',
    'route_task', 'dispatch_task',
    # 参数管理器
    'ParameterManager',
    # 配置管理器
    'ModelConfig', 'ModelConfigManager',
    'get_config_manager',
    'get_model_default_config', 'get_model_architecture',
    # 维度管理器
    'DimensionManager', 'DimensionConfig',
    'HardwareProfile', 'DimensionTaskType',
    'get_dimension_manager'
]


# 动态导入支持 (PEP 562)
from common.L3_0_base.base.singleton.singleton import LazyModuleLoader


def __getattr__(name):
    return LazyModuleLoader.submodule_getattr(__name__, name)
