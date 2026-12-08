# -*- coding: utf-8 -*-
"""
[P243] SpikeTrainTrainableMixin — 尖峰网络脑区（LIF 脉冲编码器）接入

职责（P145/P168 合规）：
  1. 让 VisualSpikeTrain / AuditorySpikeTrain / TouchSpikeTrain 实现
     TrainableComponent 协议，可被 WholeBrainTrainingEngine 统一调度。
  2. 自监督目标 = 神经形态稀疏编码：脉冲发放率逼近目标稀疏度
     （LIF 神经元只在显著特征上发放——信息熵压缩的生物学基础）：
       loss = (mean_firing_rate − target_rate)²
     梯度经替代梯度（surrogate spike）流回可训练投影层 input_proj，
     使编码器学习"以最少脉冲表达最多信息"。
  3. 幂等注册：register_as_trainable_component() 进 ComponentRegistry。

batch 契约（按模态自动取键）：
    visual_spike_train   → image_flat（[B, D]，pad/trunc 到 dim）
    auditory_spike_train → audio_flat / mel_spectrogram
    touch_spike_train    → touch_flat（[B, 32]）

L8 纪律：无输入 → raise ValueError（联合步跳过该组件不阻塞）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)

# 模态 → batch 键候选（按注册名匹配）
_INPUT_KEYS: Dict[str, List[str]] = {
    "visual_spike_train": ["image_flat", "visual_flat"],
    "auditory_spike_train": ["audio_flat", "mel_flat", "mel_spectrogram"],
    "touch_spike_train": ["touch_flat", "tactile_flat"],
}


class SpikeTrainTrainableMixin:
    """SpikeTrain 系列的可训练组件实现（尖峰网络脑区）"""

    target_rate: float = 0.1  # 目标脉冲稀疏度（可覆写）

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "visual_spike_train")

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
        """稀疏编码步：脉冲发放率 → 目标稀疏度（不自 backward）"""
        name = self.get_component_name()
        keys = _INPUT_KEYS.get(name, ["image_flat"])
        x = None
        for k in keys:
            v = batch.get(k)
            if v is not None:
                x = v
                break
        if x is None:
            raise ValueError(f"尖峰网络 {name} batch 缺少 {keys} 任一键")
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.float()
        spikes, _ = self.forward(x)  # (B, steps, dim)
        rate = float(spikes.mean().detach())
        loss = (spikes.mean() - self.target_rate) ** 2
        return TrainStepResult(
            loss=loss,
            metrics={
                "spike_loss": float(loss.detach()),
                "spike_rate": rate,
                "target_rate": self.target_rate,
            },
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P242 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True
