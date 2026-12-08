# -*- coding: utf-8 -*-
"""
[P244] MultimodalCognitiveMatrixTrainableMixin — 多模态融合认知矩阵脑区接入

职责（P145/P168 合规）：
  1. 让 MultimodalCognitiveMatrix 实现 TrainableComponent 协议，可被
     WholeBrainTrainingEngine 统一调度（不自 backward，引擎统一）。
  2. 自监督目标 = 多模态融合重构（复用 P1-2/P207 已设计损失）：
       - forward(x, spike) 门控融合 state + spike → (B, state_dim)
       - L = L_recon（反投影重建）+ λ_sp·L_sparsity（脉冲稀疏）
             + λ_coh·L_coherence（认知状态时间平滑）
     语义：认知矩阵学习"把视觉/脉冲等多源状态融合成一个统一状态表示，
     且融合后的表示能反投影回原始输入（信息不丢失）"。
  3. 幂等注册：register_as_trainable_component() 进 ComponentRegistry。

batch 契约：
    {"cognitive_input": [B, D]}（必需，扩展/截断到 total_dim）
    {"spike_output"|"touch_flat": 可选融合脉冲}（提供则走门控融合分支）
    {"cognitive_state": [B, state_dim] 可选一致性目标}

L8 纪律：无输入 → raise ValueError（联合步跳过该组件不阻塞）。
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)


class MultimodalCognitiveMatrixTrainableMixin:
    """MultimodalCognitiveMatrix 的可训练组件实现（多模态融合脑区）"""

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "multimodal_cognitive_matrix")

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
        """多模态融合重构步：复用 train_sensory_step 损失（不自 backward）"""
        sensory = batch.get("cognitive_input")
        if sensory is None:
            sensory = batch.get("image_flat")
        if sensory is None:
            raise ValueError("多模态认知矩阵 batch 缺少 cognitive_input/image_flat")
        if not torch.is_tensor(sensory):
            sensory = torch.as_tensor(sensory, dtype=torch.float32)
        sensory = sensory.float()
        spike = batch.get("spike_output")
        if spike is None:
            spike = batch.get("touch_flat")
        if spike is not None and torch.is_tensor(spike) and spike.dim() == 3:
            # 3D 脉冲序列 (B, steps, dim) → 时间平均 (B, dim)，对齐 forward 门控融合契约
            spike = spike.mean(dim=1)
        cs = batch.get("cognitive_state")
        metrics = self.train_sensory_step(
            sensory=sensory,
            cognitive_state=cs,
            spike=spike,
        )
        loss = metrics.get("loss")
        if not isinstance(loss, torch.Tensor):
            raise ValueError("多模态认知矩阵 train_sensory_step 未返回 tensor loss")
        clean = {k: v for k, v in metrics.items()
                 if isinstance(v, (int, float)) and k != "loss"}
        return TrainStepResult(
            loss=loss,
            metrics=clean,
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P243 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
