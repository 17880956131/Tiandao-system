# -*- coding: utf-8 -*-
"""
训练相关纯接口和数据结构（L1层：纯定义层）

从L3_0_base.base.trainer.trainable_component下沉而来：
- 纯数据结构：TrainStepResult、ComponentTrainConfig
- 纯接口：TrainableComponent (Protocol)

具体实现（BaseTrainableComponent）仍留在L3层。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import torch
import torch.nn as nn


@dataclass
class TrainStepResult:
    """训练步骤结果"""
    loss: torch.Tensor
    metrics: Dict[str, float] = field(default_factory=dict)
    auxiliary_losses: Dict[str, torch.Tensor] = field(default_factory=dict)
    logits: Optional[Any] = None
    hidden_states: Optional[Any] = None

    def total_loss(self) -> torch.Tensor:
        """计算总损失（主损失 + 辅助损失）"""
        total = self.loss
        for aux_loss in self.auxiliary_losses.values():
            total = total + aux_loss
        return total


@dataclass
class ComponentTrainConfig:
    """组件训练配置"""
    name: str
    enabled: bool = True
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    freeze: bool = False
    grad_clip: Optional[float] = None
    loss_weight: float = 1.0
    train_every_n_steps: int = 1  # 每N步训练一次（用于稀疏训练的组件）
    max_grad_norm: Optional[float] = None


@runtime_checkable
class TrainableComponent(Protocol):
    """
    可训练组件协议（运行时检查）

    所有需要参与全脑训练的组件必须实现以下方法。
    组件不需要继承此类，只需实现这些方法即可（鸭子类型）。
    """

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数列表"""
        ...

    def get_component_name(self) -> str:
        """获取组件名称（用于配置和日志）"""
        ...

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """
        执行单步训练

        Args:
            batch: 训练数据批次
            global_step: 全局训练步数

        Returns:
            TrainStepResult: 包含损失、指标、辅助损失
        """
        ...

    def get_default_train_config(self) -> ComponentTrainConfig:
        """获取默认训练配置"""
        ...

    def get_train_config(self) -> ComponentTrainConfig:
        """获取当前训练配置（优先使用已设置的配置，否则返回默认配置）"""
        ...

    def is_trainable(self) -> bool:
        """检查组件是否可训练（enabled 且 未冻结 且 有可训练参数）"""
        ...
