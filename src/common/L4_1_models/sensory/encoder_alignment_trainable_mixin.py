# -*- coding: utf-8 -*-
"""
[P242] EncoderAlignmentTrainableMixin — 多模态对齐脑区（P118-P1 对齐层）接入

职责（P145/P168 合规）：
  1. 让 EncoderAlignmentLayer 实现 TrainableComponent 协议，可被
     WholeBrainTrainingEngine.train_component_step / train_joint_step 统一调度。
  2. 训练目标 = 特征空间对齐（与文件头 P118-P1 语义一致）：
       - SpikeTrain 脉冲序列（训练路径）→ 时间池化 → 投影 → 对齐空间
       - AudioEncoder 输出（推理路径）→ 投影 → 对齐空间
       - loss = 1 − 余弦相似度（温度缩放）→ 两套编码空间收敛到同一语义空间
     "不同编码方式最终汇聚到同一语义空间"——人脑感觉皮层发育的生物学类比。
  3. 幂等注册：register_as_trainable_component() 进 ComponentRegistry。

batch 契约：
    {"spike_output": [B, steps, spike_dim], "cnn_output": [B, cnn_dim]}
    别名兼容：spike_sequence / audio_flat。

L8 纪律：任一输入缺失 → raise ValueError（联合步跳过该组件不阻塞）。
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)


class EncoderAlignmentTrainableMixin:
    """EncoderAlignmentLayer 的 TrainableComponent 实现（多模态对齐脑区）"""

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "encoder_alignment")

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
        """特征空间对齐步：SpikeTrain ↔ AudioEncoder 余弦对齐（不自 backward）"""
        spike = batch.get("spike_output")
        if spike is None:
            spike = batch.get("spike_sequence")
        cnn = batch.get("cnn_output")
        if cnn is None:
            cnn = batch.get("audio_flat")
        if spike is None or cnn is None:
            raise ValueError("多模态对齐 batch 缺少 spike_output 或 cnn_output")
        spike = spike.float()
        cnn = cnn.float()
        if spike.dim() == 2:
            spike = spike.unsqueeze(1).expand(-1, self.spike_steps, -1)
        if cnn.dim() == 1:
            cnn = cnn.unsqueeze(0)
        loss = self.alignment_loss(spike, cnn)
        return TrainStepResult(
            loss=loss,
            metrics={"alignment_loss": float(loss.detach())},
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239/P240/P241 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
