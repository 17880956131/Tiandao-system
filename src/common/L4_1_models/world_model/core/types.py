# DEPRECATED: Use common.L3_0_base.base_world_model instead.
# This file kept for backward compatibility with engines/modeling/models/world_model/.
"""
世界模型核心类型定义 — 向后兼容重导出层

类型定义已统一到 common.L3_0_base.base_world_model。
本文件保留以维持 engines/modeling/models/world_model/ 内部相对导入路径
（..core.types）的可用性，不引入新的重复定义。
"""

from common.L3_0_base.base.world.model import (
    WorldModelConfig,
    WorldModelState,
    WorldModelObservation,
    WorldModelPrediction,
    ModelPerformance,
    ModelStateAlignment,
    WorldModelTrainingResult,
    AlgorithmType,
)


__all__ = [
    'WorldModelConfig',
    'WorldModelState',
    'WorldModelPrediction',
    'WorldModelObservation',
    'ModelPerformance',
    'ModelStateAlignment',
    'WorldModelTrainingResult',
    'AlgorithmType',
]
