# -*- coding: utf-8 -*-
"""
[P245] MultimodalFusionMultimodalTrainableMixin — 多模态融合区脑区接入

职责（P145/P168 合规）：
  1. 让 MultimodalFusionMultimodal 实现 TrainableComponent 协议，可被
     WholeBrainTrainingEngine 统一调度（不自 backward，引擎统一）。
  2. 自监督目标 = **多模态一致性融合**：
       - 从共享 batch 取 image_flat / audio_flat / touch_flat（pad/trunc
         到 hidden_dim）构造多模态 dict
       - fused = forward(modalities)  （attention/cross/gate/mlp 融合策略）
       - target = 各模态特征（截到 output_dim）的逐元素均值
       - L = MSE(fused, target) × 0.1
     语义：融合网络应学得比"简单均值"更好的统一表示（注意力权重学出
     各模态相对重要性）；loss 可梯度、有语义、无外部运行时依赖。
  3. 旧 `train_step(x, target, optimizer)`（自带 backward/step 的训练孤岛
     模式）改名 `train_step_legacy` 保留；新协议由 Mixin 提供。

batch 契约：
    {"image_flat"|"audio_flat"|"touch_flat": [B, D]}（至少一个）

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


class MultimodalFusionMultimodalTrainableMixin:
    """MultimodalFusionMultimodal 的可训练组件实现（多模态融合脑区）"""

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "multimodal_fusion")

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
        """多模态一致性融合步（不自 backward）"""
        mods: Dict[str, torch.Tensor] = {}
        for key in ("image_flat", "audio_flat", "touch_flat"):
            feat = batch.get(key)
            if feat is None:
                continue
            if not torch.is_tensor(feat):
                feat = torch.as_tensor(feat, dtype=torch.float32)
            feat = feat.float()
            if feat.dim() == 3:
                feat = feat.mean(dim=1)  # (B, steps, dim) → (B, dim)
            if feat.shape[-1] != self.hidden_dim:
                if feat.shape[-1] < self.hidden_dim:
                    feat = F.pad(feat, (0, self.hidden_dim - feat.shape[-1]))
                else:
                    feat = feat[:, :self.hidden_dim]
            mods[key] = feat
        if not mods:
            raise ValueError("多模态融合 batch 缺少 image_flat/audio_flat/touch_flat")

        fused = self.forward(mods)
        if fused.dim() == 1:
            fused = fused.unsqueeze(0)
        if fused.shape[-1] != self.output_dim:
            raise ValueError(f"融合输出维度 {fused.shape[-1]} != output_dim {self.output_dim}")

        # 目标：各模态特征截到 output_dim 的逐元素均值（融合应优于均值）
        parts = []
        for feat in mods.values():
            t = feat[:, :self.output_dim]
            if t.shape[-1] < self.output_dim:
                t = F.pad(t, (0, self.output_dim - t.shape[-1]))
            parts.append(t)
        target = torch.stack(parts).mean(dim=0)
        loss = F.mse_loss(fused, target) * 0.1
        return TrainStepResult(
            loss=loss,
            metrics={"fusion_loss": float(loss.item())},
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P244 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
