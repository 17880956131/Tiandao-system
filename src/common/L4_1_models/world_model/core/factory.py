# -*- coding: utf-8 -*-
"""
世界模型工厂类 - 融入杨立昆JEPA和能量模型思想

提供根据配置动态创建世界模型的能力
"""
from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional, Type, Union
import os
import yaml

from .types import WorldModelConfig
from .interface import IWorldModel
from ..component_set.integration.ensemble.integrator import (
    WorldModelIntegrator,
    OutputEnsemble,
    EnsembleStrategy,
)


class WorldModelFactoryWorldModel(BaseModule):
    """世界模型工厂类"""

    _registry: Dict[str, Type[IWorldModel]] = {}

    @classmethod
    def register(cls, model_type: str, model_class: Type[IWorldModel]) -> None:
        """注册模型类型"""
        cls._registry[model_type] = model_class

    @classmethod
    def unregister(cls, model_type: str) -> None:
        """注销模型类型"""
        if model_type in cls._registry:
            del cls._registry[model_type]

    @classmethod
    def list_available_models(cls) -> List[str]:
        """列出可用的模型类型"""
        return list(cls._registry.keys())

    @classmethod
    def create(
        cls,
        model_type: str,
        config: Optional[WorldModelConfig] = None,
        **kwargs
    ) -> IWorldModel:
        """根据类型创建世界模型

        Args:
            model_type: 模型类型
            config: 配置对象
            **kwargs: 额外参数

        Returns:
            创建的世界模型实例
        """
        if model_type not in cls._registry:
            raise ValueError(f"Unknown world model type: {model_type}. "
                           f"Available types: {cls.list_available_models()}")

        model_class = cls._registry[model_type]

        if config is None:
            config = WorldModelConfig(model_type=model_type)

        return model_class(config, **kwargs)

    @classmethod
    def create_from_config(cls, config_path: str) -> IWorldModel:
        """从配置文件加载配置并创建模型

        Args:
            config_path: 配置文件路径

        Returns:
            创建的世界模型实例
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        model_type = config_dict.pop("model_type", "basic")
        config = WorldModelConfig.from_dict(config_dict)
        config.model_type = model_type

        return cls.create(model_type, config)


class WorldModelBuilder(BaseModule):
    """世界模型构建器"""

    def __init__(self):
        self._config = WorldModelConfig()
        self._kwargs = {}

    def with_type(self, model_type: str) -> 'WorldModelBuilder':
        """设置模型类型"""
        self._config.model_type = model_type
        return self

    def with_dimensions(
        self,
        latent_dim: int = 256,
        action_dim: int = 64,
        hidden_dim: int = 512
    ) -> 'WorldModelBuilder':
        """设置维度参数"""
        self._config.latent_dim = latent_dim
        self._config.action_dim = action_dim
        self._config.hidden_dim = hidden_dim
        return self

    def with_prediction_horizon(self, horizon: int) -> 'WorldModelBuilder':
        """设置预测时间范围"""
        self._config.prediction_horizon = horizon
        return self

    def with_device(self, device: str) -> 'WorldModelBuilder':
        """设置设备"""
        self._config.device = device
        return self

    def with_physics_engine(self, engine: str) -> 'WorldModelBuilder':
        """设置物理引擎类型"""
        self._config.physics_engine = engine
        return self

    def with_component(self, component_name: str, enabled: bool) -> 'WorldModelBuilder':
        """设置组件启用状态"""
        if component_name == "visual":
            self._config.enable_visual = enabled
        elif component_name == "physics":
            self._config.enable_physics = enabled
        elif component_name == "cognitive":
            self._config.enable_cognitive = enabled
        elif component_name == "alignment":
            self._config.enable_alignment = enabled
        elif component_name == "jepa":
            self._config.enable_jepa = enabled
        elif component_name == "energy":
            self._config.enable_energy = enabled
        elif component_name == "hierarchical":
            self._config.enable_hierarchical = enabled
        elif component_name == "causal":
            self._config.enable_causal = enabled
        elif component_name == "feedback":
            self._config.enable_feedback = enabled
        return self

    def with_config(self, config: WorldModelConfig) -> 'WorldModelBuilder':
        """使用完整配置"""
        self._config = config
        return self

    def with_kwargs(self, **kwargs) -> 'WorldModelBuilder':
        """添加额外参数"""
        self._kwargs.update(kwargs)
        return self

    def build(self) -> IWorldModel:
        """构建世界模型"""
        return WorldModelFactoryWorldModel.create(
            self._config.model_type,
            self._config,
            **self._kwargs
        )


def create_world_model(
    model_type: str = "basic",
    config: Optional[Union[WorldModelConfig, Dict[str, Any]]] = None,
    **kwargs
) -> IWorldModel:
    """便捷函数：创建世界模型

    Args:
        model_type: 模型类型
        config: 配置对象或字典
        **kwargs: 额外参数

    Returns:
        创建的世界模型实例
    """
    if isinstance(config, dict):
        config = WorldModelConfig.from_dict(config)
    elif config is None:
        config = WorldModelConfig(model_type=model_type)

    return WorldModelFactoryWorldModel.create(model_type, config, **kwargs)


def _register_default_models():
    """注册默认模型类型（延迟导入以避免循环依赖）"""
    try:
        from ..models import (
            UnifiedWorldModel,
            SimplifiedWorldModel,
            FastWorldModel,
            VisionWorldModel,
            AlignedWorldModel,
            PDEWorldModel,
            LecunWorldModel,
            JEPAWorldModel,
            ClosedLoopWorldModel,
        )
    except ImportError as e:
        import logging
        logging.getLogger(__name__).warning("世界模型默认注册失败: %s", e)
        return

    def _l3_adapter(model_cls):
        """适配 L3 基础类（首参为 latent_dim），转换工厂的 config-first 调用约定。"""
        def factory(config, **kwargs):
            return model_cls(
                latent_dim=config.latent_dim,
                hidden_dim=config.hidden_dim,
                device=config.device,
                **kwargs,
            )
        return factory

    # config-first 类：直接接受 config 参数
    WorldModelFactoryWorldModel.register("unified", UnifiedWorldModel)
    WorldModelFactoryWorldModel.register("vision", VisionWorldModel)
    WorldModelFactoryWorldModel.register("aligned", AlignedWorldModel)
    WorldModelFactoryWorldModel.register("pde", PDEWorldModel)
    WorldModelFactoryWorldModel.register("lecun", LecunWorldModel)
    WorldModelFactoryWorldModel.register("jepa", JEPAWorldModel)
    WorldModelFactoryWorldModel.register("closed_loop", ClosedLoopWorldModel)

    # L3 基础类：经适配包装，保持与工厂 create(config) 契约一致
    simplified_factory = _l3_adapter(SimplifiedWorldModel)
    fast_factory = _l3_adapter(FastWorldModel)
    WorldModelFactoryWorldModel.register("basic", simplified_factory)
    WorldModelFactoryWorldModel.register("simplified", simplified_factory)
    WorldModelFactoryWorldModel.register("fast", fast_factory)


_register_default_models()


class EnsembleBuilder(BaseModule):
    """世界模型集成构建器"""

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._weights: Optional[Dict[str, float]] = None
        self._strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED_MEAN
        self._energy_model: Optional[Any] = None

    def add_model(self, name: str, model: Any, weight: Optional[float] = None) -> 'EnsembleBuilder':
        """添加模型到集成"""
        self._models[name] = model
        if weight is not None:
            if self._weights is None:
                self._weights = {}
            self._weights[name] = weight
        return self

    def with_strategy(self, strategy: EnsembleStrategy) -> 'EnsembleBuilder':
        """设置集成策略"""
        self._strategy = strategy
        return self

    def with_weights(self, weights: Dict[str, float]) -> 'EnsembleBuilder':
        """设置权重"""
        self._weights = weights
        return self

    def with_energy_model(self, energy_model: Any) -> 'EnsembleBuilder':
        """设置能量模型（用于能量加权集成）"""
        self._energy_model = energy_model
        return self

    def build_output_ensemble(self) -> OutputEnsemble:
        """构建输出集成器"""
        return OutputEnsemble(
            models=self._models,
            strategy=self._strategy,
            weights=self._weights
        )

    def build_integrator(self) -> WorldModelIntegrator:
        """构建完整的世界模型集成器"""
        integrator = WorldModelIntegrator()
        if self._models:
            if self._energy_model is not None:
                integrator.setup_energy_ensemble(
                    models=self._models,
                    energy_model=self._energy_model,
                    base_weights=self._weights
                )
            else:
                integrator.setup_output_ensemble(
                    models=self._models,
                    strategy=self._strategy,
                    weights=self._weights
                )
        return integrator


def create_ensemble_builder() -> EnsembleBuilder:
    """便捷函数：创建集成构建器"""
    return EnsembleBuilder()


def create_world_model_integrator(
    models: Optional[Dict[str, Any]] = None,
    strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED_MEAN,
    weights: Optional[Dict[str, float]] = None,
    energy_model: Optional[Any] = None
) -> WorldModelIntegrator:
    """便捷函数：创建世界模型集成器

    Args:
        models: 模型字典 {name: model}
        strategy: 集成策略
        weights: 权重字典
        energy_model: 能量模型（可选）

    Returns:
        WorldModelIntegrator: 世界模型集成器
    """
    integrator = WorldModelIntegrator()
    if models:
        if energy_model is not None:
            integrator.setup_energy_ensemble(models, energy_model, weights)
        else:
            integrator.setup_output_ensemble(models, strategy, weights)
    return integrator


# [Phase 6.5 P3 P4 修复] 类名别名兼容：
# world_model/__init__.py 与外部均以 WorldModelFactory 引用，
# 实际类名为 WorldModelFactoryWorldModel，补充兼容别名。
WorldModelFactory = WorldModelFactoryWorldModel

