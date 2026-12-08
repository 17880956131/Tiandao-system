# -*- coding: utf-8 -*-
"""P929 WaveToUnifiedHead：5D 中文四模态波值 → 256D 统一表征投影头。

规则 Y：可学习投影（线性层）= 可学景观，继承 BaseTrainableComponent，
train_step 返回 TrainStepResult（P0-2：loss 必须带 grad_fn，禁止返回 dict/tuple/float）。
参数进统一优化器（P145 禁止独立训练器/独立 backward）。
默认 enabled=false/status=registered（生产零启用，启用前提待项③真实语义验证拍板）。
"""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class WaveToUnifiedHead(BaseTrainableComponent):
    """5D 波值(energy/entropy/attention/dominant_freq_x/dominant_freq_y) -> 256D unified_latent。"""

    def __init__(self, in_dim: int = 5, unified_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(in_dim, unified_dim)
        self._in_dim = in_dim
        self._unified_dim = unified_dim

    def get_component_name(self) -> str:
        return "wave_to_unified_head"

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.proj(wave)

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        wave = batch.get("chinese_wave")
        target = batch.get("unified_latent")
        if wave is None or target is None:
            # P0-2 状态降级：缺键时返回零损失占位，不抛错
            dummy = torch.zeros(1, requires_grad=True)
            return TrainStepResult(loss=dummy, metrics={"loss": 0.0, "skipped": True}, auxiliary_losses={})
        z = self.proj(wave)
        cos = F.cosine_similarity(z, target, dim=-1).mean()
        loss = 1.0 - cos
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss), "cos": float(cos)},
            auxiliary_losses={},
        )
