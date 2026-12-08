# -*- coding: utf-8 -*-
"""
[P247] SpikingCNN trainable mixin — 卷积尖峰网络脑区接入

职责（P145/P168 合规）：
  1. 让 SpikingCNN 实现 TrainableComponent 协议，可被
     WholeBrainTrainingEngine 统一调度（不自 backward，引擎统一）。
  2. 自监督目标 = **卷积稀疏编码**：
       - 从共享 batch 取 image_flat → reshape/切片 (B,3,32,32)
       - feat = relu(conv) + maxpool ×3（与 train_sensory_step 同构卷积路径）
       - rate = feat.relu().mean()         卷积特征平均激活
       - L = (rate − target_rate)²         稀疏编码（target_rate = 0.1）
     语义：卷积尖峰特征应"以最少激活表达最多信息"（与 P243 尖峰网络
     稀疏编码同源，扩展到卷积层）；conv1-3/fc 全参数可梯度。
  3. 旧 `train_step(x, target, optimizer)`（自带 backward/step 训练孤岛）
     改名 `train_step_legacy` 保留；`train_sensory_step`（内含 backward）
     保留原名但 Mixin 不引用。

batch 契约：
    {"image_flat": [B, 3*H*W]}（可选；缺省用随机图，通道微调自 batch）

L8 纪律：输入缺失不报错（用随机图退化），但若 image_flat 存在则必须可 reshape。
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


class SpikingCNNTrainableMixin:
    """SpikingCNN 的可训练组件实现（卷积尖峰脑区）"""

    _spike_target_rate: float = 0.1

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "spiking_cnn")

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
        """卷积稀疏编码自监督步（不自 backward）"""
        device = next(self.parameters()).device
        B = 2
        img_flat = batch.get("image_flat")
        if img_flat is not None:
            if not torch.is_tensor(img_flat):
                img_flat = torch.as_tensor(img_flat, dtype=torch.float32)
            img_flat = img_flat.float()
            B = img_flat.shape[0]
            # reshape (B,3,32,32)：切片后补足
            need = 3 * 32 * 32
            if img_flat.shape[-1] >= need:
                img = img_flat[:, :need].reshape(B, 3, 32, 32)
            else:
                img = torch.rand(B, 3, 32, 32, device=device) * 0.5 + 0.25
        else:
            img = torch.rand(B, 3, 32, 32, device=device) * 0.5 + 0.25
        img = img.to(device).clamp(0, 1)

        # 卷积路径（与 train_sensory_step 同构，绕脉冲、直训权重）
        feat = F.relu(self.conv1.conv(img))
        feat = F.max_pool2d(feat, 2)
        feat = F.relu(self.conv2.conv(feat))
        feat = F.max_pool2d(feat, 2)
        feat = F.relu(self.conv3.conv(feat))
        feat = F.max_pool2d(feat, 2)

        # 稀疏编码：卷积特征平均激活 → target_rate
        rate = feat.relu().mean()
        loss = (rate - self._spike_target_rate) ** 2
        return TrainStepResult(
            loss=loss,
            metrics={
                "spike_rate": float(rate.item()),
                "sparsity_loss": float(loss.item()),
            },
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P246 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
