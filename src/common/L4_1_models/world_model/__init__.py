# -*- coding: utf-8 -*-
"""
世界模型模块 - 统一导出接口

提供所有世界模型组件的统一导出入口，支持延迟加载
"""
import importlib
import logging
_logger = logging.getLogger(__name__)

# 核心接口导出
__all__ = [
    # 核心类型
    'WorldModelConfig',
    'WorldModelState',
    'WorldModelPrediction',
    'WorldModelObservation',
    # 接口和基类
    'IWorldModel',
    'BaseWorldModel',
    # 工厂和构建器
    'WorldModelFactory',
    'WorldModelBuilder',
    'create_world_model',
    'EnsembleBuilder',
    'create_ensemble_builder',
    'create_world_model_integrator',
    # 模型实现
    'UnifiedWorldModel',
    'SimplifiedWorldModel',
    'LightweightWorldModel',
    'FastWorldModel',
    'VisionWorldModel',
    'AlignedWorldModel',
    'PhysicsPDEWorldModel',
    'PDEWorldModel',
    'PDEWorldModelSpecialized',
    # 感知组件
    'OpticalFlow',
    'VisionEncoder',
    'DepthEstimator',
    'MultiModalPerception',
    # 物理组件
    'PDEPhysics',
    'NewtonianPhysics',
    'MujocoPhysics',
    # 认知组件
    'DiffusionPredictor',
    'RecurrentMemory',
    'AttentionMemory',
    'CognitiveEnsemble',
    # 对齐组件
    'StateAligner',
    'FeatureAligner',
    'MultiModelAligner',
    'AlignmentEnsemble',
    # 集成组件
    'EnsembleStrategy',
    'ModelType',
    'EnsembleResult',
    'OutputEnsemble',
    'ParameterAverager',
    'InitializationAverager',
    'EnergyWeightedEnsemble',
    'WorldModelIntegrator',
]

# 核心类型
from .core.types import (
    WorldModelConfig,
    WorldModelState,
    WorldModelPrediction,
    WorldModelObservation,
)

# 接口和基类
from .core.interface import IWorldModel
from .core.base_model import BaseWorldModel

# 工厂和构建器
from .core.factory import (
    WorldModelFactory,
    WorldModelBuilder,
    create_world_model,
    EnsembleBuilder,
    create_ensemble_builder,
    create_world_model_integrator,
)

# 模型实现（延迟导入）
_model_classes = {
    'UnifiedWorldModel': 'models.unified',
    'SimplifiedWorldModel': 'models.simplified_model',
    'LightweightWorldModel': 'models.simplified_model',
    'FastWorldModel': 'models.simplified_model',
    'VisionWorldModel': 'models.specialized',
    'AlignedWorldModel': 'models.specialized',
    'PhysicsPDEWorldModel': 'models.specialized',
    'PDEWorldModel': 'models.specialized',
    'PDEWorldModelSpecialized': 'models.specialized',
}

# 组件（延迟导入）
_component_classes = {
    # 感知组件
    'OpticalFlow': 'components.perception_optical_flow',
    'VisionEncoder': 'components.perception_vision_encoder',
    'DepthEstimator': 'components.perception_depth_estimator',
    'MultiModalPerception': 'components.perception_multimodal_perception',
    # 物理组件
    'PDEPhysics': 'components.physics_pde_physics',
    'NewtonianPhysics': 'components.physics_newtonian_physics',
    'MujocoPhysics': 'components.physics_mujoco_physics',
    # 认知组件
    'DiffusionPredictor': 'components.cognitive_diffusion',
    'RecurrentMemory': 'components.cognitive_recurrent',
    'AttentionMemory': 'components.cognitive_attention_memory',
    'CognitiveEnsemble': 'components.cognitive_ensemble',
    # 对齐组件
    'StateAligner': 'components.alignment_state_aligner',
    'FeatureAligner': 'components.alignment_feature_aligner',
    'MultiModelAligner': 'components.alignment_multi_model_aligner',
    'AlignmentEnsemble': 'components.alignment_ensemble',
    # 集成组件
    'EnsembleStrategy': 'components.integration_ensemble_integrator',
    'ModelType': 'components.integration_ensemble_integrator',
    'EnsembleResult': 'components.integration_ensemble_integrator',
    'OutputEnsemble': 'components.integration_ensemble_integrator',
    'ParameterAverager': 'components.integration_ensemble_integrator',
    'InitializationAverager': 'components.integration_ensemble_integrator',
    'EnergyWeightedEnsemble': 'components.integration_ensemble_integrator',
    'WorldModelIntegrator': 'components.integration_ensemble_integrator',
}


def __getattr__(name):
    """PEP 562 延迟加载子模块和类"""
    # 首先尝试模型类
    if name in _model_classes:
        module_name = _model_classes[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)
    
    # 然后尝试组件类
    if name in _component_classes:
        module_name = _component_classes[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)
    
    # 然后尝试子模块导入
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:
        _logger.debug("__getattr__ 执行失败: %s", e)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")