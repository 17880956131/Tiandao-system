# -*- coding: utf-8 -*-
"""
[P241] JepaTrainableComponentMixin — 世界模型脑区（JEPA）全脑训练接入

职责（环环相扣，P145/P168 合规）：
  1. 让 JEPAEncoder 实现 TrainableComponent 协议，可被
     WholeBrainTrainingEngine.train_component_step / train_joint_step 统一调度。
  2. JEPA 自监督训练目标（LeCun JEPA 语义 = 预测潜在表示，不自 backward）：
       - 编码当前观测 → z（encoder）
       - 投影头 → p（projection_head）
       - 目标 = 相邻时刻观测的编码 z'（stop-grad，世界模型"预测下一步"）
       - loss = 2 - cosine(p, z')（BYOL/SimSiam 风格，避免退化解）
  3. 幂等注册：register_as_trainable_component() 进 ComponentRegistry。

batch 契约：
    {"visual_obs": [B, visual_dim]} 或 {"image_flat": [B, D]}（世界模型取视觉状态）
    单样本（B=1）时 roll 退化为自一致目标，仍可训练不崩溃。

L8 纪律：无输入 → raise ValueError（联合步跳过该组件不阻塞）。
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)


class JepaTrainableComponentMixin:
    """JEPAEncoder 的 TrainableComponent 实现（世界模型脑区，P145 协议）"""

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "jepa_world_model")

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            learning_rate=1e-4,
            loss_weight=1.0,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        return self.get_default_train_config()

    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        """JEPA 自监督步：预测下一时刻潜在表示（cosine 对齐，stop-grad 目标）

        batch: {"visual_obs": [B, visual_dim]}（相邻样本 = 时序相邻观测）
        """
        obs = batch.get("visual_obs")
        if obs is None:
            obs = batch.get("image_flat")
        if obs is None:
            raise ValueError("世界模型 batch 缺少 visual_obs/image_flat")
        obs = obs.float()
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        emb = self.forward(obs)  # z: [B, embedding_dim]
        proj = self.projection_head(emb)  # p: [B, embedding_dim]
        with torch.no_grad():
            target = self.forward(obs.roll(-1, dims=0)).detach()  # 下一时刻 z'
        loss = 2.0 - F.cosine_similarity(proj, target, dim=-1).mean()
        return TrainStepResult(
            loss=loss,
            metrics={"jepa_loss": float(loss.detach())},
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239/P240 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
