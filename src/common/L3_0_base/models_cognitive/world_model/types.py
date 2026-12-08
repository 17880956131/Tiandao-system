# -*- coding: utf-8 -*-
"""世界模型类型定义（向后兼容层）

类型定义已统一到 foundation.L3_0_base.base_world_model。
本文件保留兼容性，从 foundation 重导出。
"""

from common.L3_0_base.base.world.model import (
    WorldModelConfig,
    WorldModelObservation,
    WorldModelPrediction,
    WorldModelTrainingResult,
)


def create_config(latent_dim: int = 128, hidden_dim: int = 256,
                 device: str = "auto", learning_rate: float = 1e-4) -> WorldModelConfig:
    """创建配置（兼容旧接口）"""
    return WorldModelConfig(
        latent_dim=latent_dim, hidden_dim=hidden_dim,
        device=device, learning_rate=learning_rate
    )


def create_observation(observation, timestamp: float, **kwargs) -> WorldModelObservation:
    """创建观测（兼容旧接口）"""
    return WorldModelObservation(
        observation=observation, timestamp=timestamp, metadata=kwargs
    )


def create_prediction(latent_state, next_latent,
                    processing_time: float, **kwargs) -> WorldModelPrediction:
    """创建预测（兼容旧接口）"""
    return WorldModelPrediction(
        latent_state=latent_state, next_latent_prediction=next_latent,
        processing_time=processing_time, **kwargs
    )


__all__ = [
    "WorldModelConfig",
    "WorldModelObservation",
    "WorldModelPrediction",
    "WorldModelTrainingResult",
    "create_config",
    "create_observation",
    "create_prediction",
]
