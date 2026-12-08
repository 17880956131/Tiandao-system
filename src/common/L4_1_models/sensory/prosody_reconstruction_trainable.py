# -*- coding: utf-8 -*-
"""[P1051] 韵律重构 TrainableComponent — 接入统一计算图的标准接口。

边界（规则 Q / P145）：
  - 只做前向 + 重构损失，不创建优化器、不 backward、不实现训练循环；
  - 共享 backbone 由装配器创建一次并随 head 注入，本组件不自行实例化；
  - 输入缺失时 L8 降级：返回与自身参数相连的零损失，metrics 标 degraded=True；
  - 无标签：目标即真实韵律特征本身（自监督重构），不读 labels。

标准 batch 键：
  - prosody_features : (B,3,T) 真实提取的原始韵律特征（pitch 为 Hz）
  - waveform         : list[np.ndarray]，无预提取特征时现场提取
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.trainer_types import TrainStepResult  # noqa: E402
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # noqa: E402
from common.L4_1_models.sensory.prosody_reconstruction import (  # noqa: E402
    ProsodyReconstructionHead,
    make_feature_extractor,
    normalize_features,
)


class ProsodyReconstructionTrainable(BaseTrainableComponent):
    """韵律自监督重构可训练组件（包装注入的重构 head，零第三方权重）。"""

    def __init__(self, head: ProsodyReconstructionHead, n_frames: int = 100) -> None:
        super().__init__()
        if not isinstance(head, ProsodyReconstructionHead):
            raise TypeError(
                "ProsodyReconstructionTrainable 需要注入 ProsodyReconstructionHead，"
                "禁止内部自建"
            )
        self.head = head
        self._extractor = make_feature_extractor(n_frames=n_frames)
        self.n_frames = n_frames

    def get_component_name(self) -> str:
        return "prosody_reconstruction"

    def _collect_features(self, batch: Dict[str, Any]) -> Optional[torch.Tensor]:
        feats = batch.get("prosody_features")
        if feats is None and batch.get("waveform") is not None:
            waveforms = batch["waveform"]
            if isinstance(waveforms, np.ndarray) and waveforms.ndim == 1:
                waveforms = [waveforms]
            extracted = [
                self._extractor.extract(np.asarray(w, dtype=np.float32))
                for w in waveforms
            ]
            feats = np.stack(extracted)
        if feats is None:
            return None
        return torch.as_tensor(feats, dtype=torch.float32)

    def _zero_loss(self, reason: str) -> TrainStepResult:
        anchor = self.head.decoder[-1].weight.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "degraded": 1.0, "reason": reason},
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")

        raw = self._collect_features(batch)
        if raw is None:
            return self._zero_loss("missing_features")

        x = normalize_features(raw)
        loss, info = self.head.reconstruction_loss(x)
        return TrainStepResult(
            loss=loss,
            metrics={
                "loss": info["loss"],
                "mae": info["mae"],
                "degraded": 0.0,
            },
        )
