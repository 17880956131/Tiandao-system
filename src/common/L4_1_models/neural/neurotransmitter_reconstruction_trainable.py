# -*- coding: utf-8 -*-
"""[P1052-批6] 神经递质自监督 TrainableComponent — 接入统一计算图。

边界（规则 Q / P145）：
  - 只做前向 + 自监督 BCE 损失，不建优化器、不 backward、不实现训练循环；
  - 共享 backbone 由装配器建一次随容器注入，本组件不自行实例化；
  - 输入缺失/形状错误时降级：返回与自身参数相连的零损失，metrics 标 degraded=True；
  - 无标签：调质目标码由真实韵律特征确定性派生，不读 labels、无 randn。

标准 batch 键：
  - real_features : (B,3,T) 真实韵律特征
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.trainer_types import TrainStepResult  # noqa: E402
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # noqa: E402
from common.L4_1_models.neural.neurotransmitter_reconstruction import (  # noqa: E402
    NeurotransmitterReconstruction,
)


class NeurotransmitterReconstructionTrainable(BaseTrainableComponent):
    """神经递质自监督重构可训练组件（包装注入的单例容器，零第三方权重）。"""

    def __init__(self, module: NeurotransmitterReconstruction) -> None:
        super().__init__()
        if not isinstance(module, NeurotransmitterReconstruction):
            raise TypeError(
                "NeurotransmitterReconstructionTrainable 需注入 "
                "NeurotransmitterReconstruction，禁止内部自建"
            )
        self.module = module

    def get_component_name(self) -> str:
        return "neurotransmitter_reconstruction"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        anchor = next(self.module.parameters()).sum() * 0.0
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

        loss, info = self.module.loss_step(real_features)
        metrics = {k: float(v) for k, v in info.items()}
        metrics["degraded"] = 0.0
        return TrainStepResult(loss=loss, metrics=metrics)
