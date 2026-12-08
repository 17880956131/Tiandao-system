# -*- coding: utf-8 -*-
"""
P151 训练孤岛治理 — 通用LegacyTrainerWrapper

将现有的独立训练类包装为TrainableComponent，注册到ComponentRegistry，
由WholeBrainTrainingEngine统一调度。禁止组件自带独立Trainer。

用法：
    from common.L3_0_base.base.trainer.legacy_trainer_wrapper import LegacyTrainerWrapper
    wrapper = LegacyTrainerWrapper(
        name="model_trainer",
        legacy_trainer=ModelTrainer(),
        train_step_fn=lambda trainer, batch, step: trainer.train_step(batch),
    )
    ComponentRegistry.get_instance().register(wrapper)
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    ComponentTrainConfig,
    ComponentRegistry,
    TrainStepResult,
)

_logger = logging.getLogger("LegacyTrainerWrapper")


class LegacyTrainerWrapper(BaseTrainableComponent):
    """通用遗留训练器包装器

    将现有的独立训练类包装为TrainableComponent，
    使其可以被WholeBrainTrainingEngine统一调度。

    包装原则：
    - 不修改原有训练类的代码
    - 通过适配器模式接入TrainableComponent接口
    - 原有训练逻辑保持不变
    - 优化器、调度器由WholeBrainTrainingEngine统一管理
    """

    def __init__(
        self,
        name: str,
        legacy_trainer: Any,
        train_step_fn: Optional[Callable] = None,
        get_params_fn: Optional[Callable] = None,
        learning_rate: float = 1e-4,
        loss_weight: float = 1.0,
    ):
        """初始化包装器

        Args:
            name: 组件名称
            legacy_trainer: 遗留训练器实例
            train_step_fn: 训练步骤函数，签名 (trainer, batch, global_step) -> loss_tensor
            get_params_fn: 获取可训练参数的函数，签名 (trainer) -> List[Parameter]
            learning_rate: 学习率
            loss_weight: 损失权重
        """
        super().__init__()
        self._name = name
        self._legacy_trainer = legacy_trainer
        self._train_step_fn = train_step_fn
        self._get_params_fn = get_params_fn
        self._lr = learning_rate
        self._loss_weight = loss_weight

        # 尝试自动发现训练方法
        if self._train_step_fn is None:
            if hasattr(legacy_trainer, "train_step"):
                self._train_step_fn = lambda t, b, s: t.train_step(b)
            elif hasattr(legacy_trainer, "step"):
                self._train_step_fn = lambda t, b, s: t.step(b)
            elif hasattr(legacy_trainer, "forward"):
                self._train_step_fn = lambda t, b, s: t.forward(b)

        _logger.info("[P151] LegacyTrainerWrapper创建: %s (包装 %s)",
                     name, type(legacy_trainer).__name__)

    def get_component_name(self) -> str:
        return self._name

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数"""
        if self._get_params_fn is not None:
            return self._get_params_fn(self._legacy_trainer)
        # 自动发现：如果legacy_trainer是nn.Module，返回其参数
        if isinstance(self._legacy_trainer, nn.Module):
            return [p for p in self._legacy_trainer.parameters() if p.requires_grad]
        # 尝试从legacy_trainer的model属性获取
        model = getattr(self._legacy_trainer, "model", None)
        if isinstance(model, nn.Module):
            return [p for p in model.parameters() if p.requires_grad]
        return []

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """执行单步训练"""
        if self._train_step_fn is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"error": "no_train_step_fn"},
            )

        try:
            result = self._train_step_fn(self._legacy_trainer, batch, global_step)

            # 处理不同的返回类型
            if isinstance(result, torch.Tensor):
                loss = result
                metrics = {"loss": loss.item()}
            elif isinstance(result, dict):
                loss = result.get("loss", torch.tensor(0.0))
                metrics = {k: v for k, v in result.items() if k != "loss"}
            elif isinstance(result, tuple) and len(result) >= 1:
                loss = result[0]
                metrics = result[1] if len(result) > 1 and isinstance(result[1], dict) else {}
            else:
                loss = torch.tensor(float(result) if result else 0.0)
                metrics = {"loss": float(result) if result else 0.0}

            if not isinstance(loss, torch.Tensor):
                loss = torch.tensor(float(loss), requires_grad=True)

            return TrainStepResult(
                loss=loss * self._loss_weight,
                metrics=metrics,
            )
        except Exception as e:
            _logger.warning("[P151] %s 训练步骤失败: %s", self._name, e)
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"error": str(e)},
            )

    def is_trainable(self) -> bool:
        """[P368] TrainableComponent 接口：检查是否可训练"""
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0


    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception:
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config
