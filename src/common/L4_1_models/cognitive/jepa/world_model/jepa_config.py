# -*- coding: utf-8 -*-
"""JEPA 配置类 — 提供合理的默认值 (2026-07-23: 从空壳 stubs 补充完整)"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class JEPAConfig:
    """JEPA (Joint Embedding Predictive Architecture) 全量配置"""
    # 编码器
    visual_dim: int = 512
    embedding_dim: int = 256
    encoder_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    encoder_dropout: float = 0.1
    use_layer_norm: bool = True

    # 层级预测
    hierarchical: bool = True
    action_dim: int = 64
    high_level_dim: int = 128
    high_level_steps: int = 5
    low_level_steps: int = 3

    # 预测器
    predictor_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    predictor_dropout: float = 0.1

    # 能量模型
    integrate_physics: bool = False
    physics_state_dim: int = 64
    energy_hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    energy_temperature: float = 1.0

    # 认知矩阵集成
    integrate_cognitive_matrix: bool = False
    cognitive_attention_dim: int = 128

    # 损失权重
    jepa_loss_weight: float = 1.0
    energy_loss_weight: float = 0.1
    contrastive_loss_weight: float = 0.1

    # 世界模型
    world_dim: int = 256
    world_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    world_dropout: float = 0.1

    # 优化
    lr: float = 0.001
    weight_decay: float = 0.0


def get_default_jepa_config() -> JEPAConfig:
    """获取默认 JEPA 配置"""
    return JEPAConfig()


def get_jepa_config_by_task(task: str) -> JEPAConfig:
    """根据任务获取 JEPA 配置（当前返回默认配置）"""
    return JEPAConfig()
