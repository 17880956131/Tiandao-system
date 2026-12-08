# -*- coding: utf-8 -*-
"""
世界模型可训练适配器 — P147阶段3.1

为BaseWorldModel动态添加TrainableComponent接口，
不创建新类，遵守P145/P146规则（禁止独立模块/重复实现）。

BaseWorldModel已有：
  - encoder: 卷积编码器 (image -> latent)
  - dynamics_predictor: 动态预测器 (latent_t -> latent_{t+1})
  - predict_dynamics: 可微预测
  - train_step: 训练方法（非标准接口）

本适配器添加标准接口：
  - get_trainable_params()
  - get_component_name()
  - get_train_config()
  - is_trainable()
  - train_step(batch, global_step) -> TrainStepResult
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    ComponentRegistry,
    TrainStepResult,
)

logger = logging.getLogger("WorldModelTrainable")


def _world_model_train_step(self, batch: dict, global_step: int) -> TrainStepResult:
    """
    标准训练接口：动力学预测损失 + 编码一致性损失

    Args:
        batch: 包含latent_state (潜在状态) 或 observation_sequence
        global_step: 全局步数

    Returns:
        TrainStepResult
    """
    latent = batch.get("latent_state")
    if latent is None:
        latent = batch.get("brain_state") or batch.get("hidden_state")
    if latent is None:
        return TrainStepResult(
            loss=torch.tensor(0.0, requires_grad=True),
            metrics={"status": "no_input"},
            auxiliary_losses={},
        )

    if latent.dim() == 1:
        latent = latent.unsqueeze(0)

    # 确保维度匹配
    if latent.size(-1) != self.latent_dim:
        if not hasattr(self, '_input_proj') or self._input_proj.in_features != latent.size(-1):
            self._input_proj = torch.nn.Linear(latent.size(-1), self.latent_dim, device=latent.device)
        latent = self._input_proj(latent)

    # 动力学预测：latent_t -> latent_{t+1}
    predicted_next = self.predict_dynamics(latent)

    # 自监督目标：下一状态应与当前状态接近（平稳性假设）
    # 实际训练中应使用真实的下一状态，这里用自监督
    target = latent.detach() * 0.9 + predicted_next.detach() * 0.1
    dynamics_loss = torch.nn.functional.mse_loss(predicted_next, target)

    # 预测一致性：多次预测应稳定
    predicted_next2 = self.predict_dynamics(predicted_next.detach())
    consistency_loss = torch.nn.functional.mse_loss(predicted_next2, predicted_next.detach())

    total_loss = dynamics_loss + 0.1 * consistency_loss

    metrics = {
        "dynamics_loss": float(dynamics_loss.item()),
        "consistency_loss": float(consistency_loss.item()),
        "latent_dim": float(self.latent_dim),
        "prediction_norm": float(predicted_next.norm().item()),
        "status": "trained",
    }

    return TrainStepResult(
        loss=total_loss,
        metrics=metrics,
        auxiliary_losses={
            "dynamics_prediction": dynamics_loss,
            "prediction_consistency": consistency_loss,
        },
    )


def _world_model_get_trainable_params(self):
    """获取可训练参数列表"""
    return [p for p in self.parameters() if p.requires_grad]


def _world_model_get_component_name(self) -> str:
    """获取组件名称"""
    return "world_model_core"


def _world_model_get_train_config(self) -> ComponentTrainConfig:
    """获取训练配置"""
    if not hasattr(self, '_train_config'):
        self._train_config = ComponentTrainConfig(
            name="world_model_core",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.3,
            train_every_n_steps=1,
        )
    return self._train_config


def _world_model_is_trainable(self) -> bool:
    """是否可训练"""
    cfg = self.get_train_config()
    return cfg.enabled and not cfg.freeze


def register_world_model(
    latent_dim: int = 128,
    hidden_dim: int = 256,
) -> Any:
    """
    创建BaseWorldModel实例并动态添加TrainableComponent接口，
    注册到全脑训练引擎。

    Args:
        latent_dim: 潜在状态维度
        hidden_dim: 隐藏层维度

    Returns:
        BaseWorldModel实例（已添加TrainableComponent接口）
    """
    from common.L4_1_models.world_model.core.base_model import BaseWorldModel

    # 创建BaseWorldModel实例（不使用内置optimizer，由全脑训练引擎统一管理）
    wm = BaseWorldModel(
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        learning_rate=1e-4,
    )

    # 动态添加TrainableComponent接口方法
    wm.get_trainable_params = _world_model_get_trainable_params.__get__(wm)
    wm.get_component_name = _world_model_get_component_name.__get__(wm)
    wm.get_train_config = _world_model_get_train_config.__get__(wm)
    wm.is_trainable = _world_model_is_trainable.__get__(wm)
    wm.train_step = _world_model_train_step.__get__(wm)

    # 注册到ComponentRegistry
    registry = ComponentRegistry.get_instance()
    try:
        registry.register(wm)
        params = sum(p.numel() for p in wm.parameters())
        logger.info(
            "世界模型核心已注册: latent_dim=%d, hidden_dim=%d, params=%d",
            latent_dim, hidden_dim, params,
        )
    except ValueError as e:
        logger.warning("register_world_model 执行失败: %s", e)
        logger.debug("世界模型核心已注册，跳过")

    return wm
