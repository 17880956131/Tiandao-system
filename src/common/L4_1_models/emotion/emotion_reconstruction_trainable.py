# -*- coding: utf-8 -*-
"""[P1052-批3] 情绪重构 TrainableComponent — 接入统一计算图的标准接口。

边界（规则 Q / P145）：
  - 只做前向 + 自监督 VAD 损失，不创建优化器、不 backward、不实现训练循环；
  - 共享 backbone + amygdala 由装配器创建一次并随 head 注入，本组件不自行实例化；
  - 输入缺失时降级：返回与自身参数相连的零损失，metrics 标 degraded=True；
  - 无标签：VAD 目标由真实音频韵律特征统计确定性派生，不读 labels。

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
from common.L4_1_models.emotion.emotion_reconstruction import (  # noqa: E402
    EmotionReconstructionHead,
)


class EmotionReconstructionTrainable(BaseTrainableComponent):
    """情绪自监督重构可训练组件（包装注入的重构 head，零第三方权重）。"""

    def __init__(self, head: EmotionReconstructionHead) -> None:
        super().__init__()
        if not isinstance(head, EmotionReconstructionHead):
            raise TypeError(
                "EmotionReconstructionTrainable 需要注入 EmotionReconstructionHead，"
                "禁止内部自建"
            )
        self.head = head

    def get_component_name(self) -> str:
        return "emotion_reconstruction"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        anchor = self.head.backbone.proj[0].weight.sum() * 0.0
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
                "vad_norm": info["vad_norm"],
                "degraded": 0.0,
            },
        )
