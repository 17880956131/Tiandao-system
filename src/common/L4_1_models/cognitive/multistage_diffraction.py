# -*- coding: utf-8 -*-
"""
多阶段衍射建模组件（experimental 扩展）

神经衍射多阶段建模（NDMN）：快照编码 -> 跨阶段衍射融合 -> 演化预测。
继承 BaseTrainableComponent（P373 合规），由 WholeBrainTrainingEngine 统一训练。

角色：全脑模型「世界模型/状态演化」子系统，负责"外部事物如何演化"
（感知 -> 快照 -> 跨阶段融合 -> 阶段预测）。

接口规范：
- get_component_name() -> str
- train_step(batch, global_step) -> TrainStepResult（loss 带 grad_fn，禁止 float）
- 禁止独立优化器 / 独立 backward；统一走 WholeBrainTrainingEngine
- batch 键名：multi_source_inputs / labels / targets（标准键，None 降级）
- 跨步状态 .detach()；禁止共享有计算图张量；动态层注册到 self
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class DiffractionAttention(nn.Module):
    """跨阶段衍射注意力：沿阶段维做余弦相似度加权融合（新增算法逻辑）。"""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, snapshots):            # [B, T, D]
        B, T, D = snapshots.shape
        q = self.proj(snapshots)
        sim = F.normalize(q, dim=-1) @ F.normalize(snapshots, dim=-1).transpose(-1, -2)
        w = F.softmax(sim, dim=-1)           # [B, T, T]
        return torch.bmm(w, snapshots)       # 跨阶段加权融合


class MultistageDiffractionComponent(BaseTrainableComponent):
    """神经衍射多阶段建模（experimental）：快照编码 -> 衍射融合 -> 演化预测。"""

    def __init__(self, hidden: int = 128, n_stages: int = 8, n_classes: int = 5,
                 **cfg):  # noqa: ARG002 — 超参数走配置
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.diffraction = DiffractionAttention(hidden)
        self.cls_head = nn.Linear(hidden, n_classes)   # 阶段分类
        self.pred_head = nn.Linear(hidden, hidden)     # 下一阶段快照
        self.evo_head = nn.Linear(hidden, hidden)      # 演化平滑

    def get_component_name(self) -> str:
        return "multistage_diffraction"

    def forward(self, batch):
        xs = batch.get("multi_source_inputs")          # [B, T, D]
        if xs is None:
            return None
        B, T, D = xs.shape
        enc = self.encoder(xs.reshape(-1, D)).reshape(B, T, -1)   # 快照编码
        fused = self.diffraction(enc)                             # 跨阶段衍射融合
        logits = self.cls_head(fused)                             # 阶段分类
        pred = self.pred_head(enc)                                # 下一阶段快照
        evo = self.evo_head(fused[:, 1:] - fused[:, :-1])          # 演化差分
        return logits, pred, evo, fused

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        out = self.forward(batch)
        if out is None:
            return TrainStepResult(loss=torch.zeros(1, requires_grad=True),
                                   metrics={}, auxiliary_losses={})
        logits, pred, evo, fused = out
        B, T, C = logits.shape
        labels = batch.get("labels")
        target = batch.get("targets")
        cls_loss = F.cross_entropy(logits.reshape(-1, C), labels.reshape(-1)) \
            if labels is not None else fused.mean() * 0.001
        pred_mse = F.mse_loss(pred, target) if target is not None else pred.mean() * 0.001
        evo_smooth = evo.pow(2).mean() * 0.01
        loss = cls_loss + pred_mse + evo_smooth
        return TrainStepResult(loss=loss, metrics={"loss": loss.item()}, auxiliary_losses={})
