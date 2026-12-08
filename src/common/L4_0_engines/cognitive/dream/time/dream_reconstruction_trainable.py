# -*- coding: utf-8 -*-
"""[P1052] 梦境重构 TrainableComponent — 接入统一计算图的标准接口。

边界（规则 Q / P145）：
  - 只做前向 + 自监督损失，不创建优化器、不 backward、不实现训练循环；
  - 共享 backbone 由装配器创建一次并随 head 注入，本组件不自行实例化；
  - 输入缺失时 L8 降级：返回与自身参数相连的零损失，metrics 标 degraded=True；
  - 无标签：curiosity/exploration 由真实音频韵律特征确定性派生，不读 labels。

标准 batch 键：
  - curiosity   : (B,1) 真实音频活跃度/能量派生的好奇信号
  - exploration : (B,3) 真实韵律统计派生的探索信号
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
from common.L4_0_engines.cognitive.dream.time.dream_reconstruction import (  # noqa: E402
    DreamReconstructionHead,
)


class DreamReconstructionTrainable(BaseTrainableComponent):
    """梦境自监督重构可训练组件（包装注入的重构 head，零第三方权重）。"""

    def __init__(self, head: DreamReconstructionHead) -> None:
        super().__init__()
        if not isinstance(head, DreamReconstructionHead):
            raise TypeError(
                "DreamReconstructionTrainable 需要注入 DreamReconstructionHead，"
                "禁止内部自建"
            )
        self.head = head

    def get_component_name(self) -> str:
        return "dream_reconstruction"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        anchor = self.head.recon_decoder.weight.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "degraded": 1.0, "reason": reason},
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")
        curiosity = batch.get("curiosity")
        exploration = batch.get("exploration")
        if curiosity is None or exploration is None:
            return self._zero_loss("missing_signals")

        curiosity = torch.as_tensor(curiosity, dtype=torch.float32)
        exploration = torch.as_tensor(exploration, dtype=torch.float32)
        if curiosity.dim() == 1:
            curiosity = curiosity.unsqueeze(-1)
        if exploration.dim() == 1:
            exploration = exploration.unsqueeze(0)

        loss, info = self.head.loss_step(curiosity, exploration)
        return TrainStepResult(
            loss=loss,
            metrics={
                "loss": info["loss"],
                "recon_loss": info["recon_loss"],
                "recon_var": info["recon_var"],
                "degraded": 0.0,
            },
        )
