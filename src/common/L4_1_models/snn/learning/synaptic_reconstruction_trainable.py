# -*- coding: utf-8 -*-
"""[P1052-批2] 突触可塑性重构 TrainableComponent — 接入统一计算图的标准接口。

边界（规则 Q / P145）：
  - 只做前向 + 自监督稳态损失，不创建优化器、不 backward、不实现训练循环；
  - 共享 backbone + controller 由装配器创建一次并随 head 注入，本组件不自行实例化；
  - 输入缺失时降级：返回与自身参数相连的零损失，metrics 标 degraded=True；
  - 无标签：脉冲由真实音频韵律特征确定性派生，不读 labels。

标准 batch 键：
  - real_features : (B,3,T) 真实语音韵律特征
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.trainer_types import TrainStepResult  # noqa: E402
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # noqa: E402
from common.L4_1_models.snn.learning.synaptic_reconstruction import (  # noqa: E402
    SynapticPlasticityHead,
)


class SynapticPlasticityTrainable(BaseTrainableComponent):
    """突触可塑性自监督重构可训练组件（包装注入的重构 head，零第三方权重）。"""

    def __init__(self, head: SynapticPlasticityHead) -> None:
        super().__init__()
        if not isinstance(head, SynapticPlasticityHead):
            raise TypeError(
                "SynapticPlasticityTrainable 需要注入 SynapticPlasticityHead，"
                "禁止内部自建"
            )
        self.head = head

    def get_component_name(self) -> str:
        return "synaptic_plasticity_reconstruction"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        anchor = self.head.controller.weights.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "degraded": 1.0, "reason": reason},
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")
        real_features = batch.get("real_features")
        if real_features is None:
            return self._zero_loss("missing_features")

        real_features = torch.as_tensor(real_features, dtype=torch.float32)
        if real_features.dim() != 3:
            return self._zero_loss("bad_feature_ndim")

        loss, info = self.head.loss_step(real_features)
        return TrainStepResult(
            loss=loss,
            metrics={
                "loss": info["loss"],
                "mean_weight": info["mean_weight"],
                "update_norm": info["update_norm"],
                "degraded": 0.0,
            },
        )
