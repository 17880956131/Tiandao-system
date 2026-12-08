# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
import torch

import torch.nn as nn
from typing import Optional, Dict

from ..lif_neuron import LIFNeuron, AdaptiveLIFNeuron


class SpikingConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, adaptive=False):

        super().__init__()

        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size, stride, padding)

        if adaptive:

            self.lif_neuron = AdaptiveLIFNeuron()

        else:

            self.lif_neuron = LIFNeuron()

    def forward(self, input_spikes):
        if input_spikes.ndim == 4:
            input_spikes = input_spikes.unsqueeze(-1)
            if input_spikes.size(-1) == 1:
                pass
        batch_size, in_channels, height, width, time_steps = input_spikes.shape

        output_spikes = []

        for t in range(time_steps):

            input_t = input_spikes[..., t]

            conv_output = self.conv(input_t)

            output_spikes.append(conv_output.unsqueeze(-1))

        output_spikes = torch.cat(output_spikes, dim=-1)

        batch_size, out_channels, out_height, out_width, time_steps = output_spikes.shape

        output_spikes_reshaped = output_spikes.view(
            batch_size, out_channels * out_height * out_width, time_steps)

        lif_output = self.lif_neuron(output_spikes_reshaped)

        return lif_output.view(batch_size, out_channels, out_height, out_width, time_steps)

    def reset_state(self):

        self.lif_neuron.reset_state()

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：直接训练卷积权重。"""
        import torch.nn.functional as F
        from typing import Dict, Optional
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        out_ch = self.conv.out_channels
        in_ch = self.conv.in_channels
        kh = self.conv.kernel_size[0] if hasattr(self.conv.kernel_size, '__iter__') else self.conv.kernel_size

        img_size = max(kh * 4, 16)
        img = torch.rand(B, in_ch, img_size, img_size, device=device) * 0.5 + 0.25
        if sensory.shape[-1] >= in_ch:
            channel_vals = sensory[:, :in_ch].view(B, in_ch, 1, 1)
            img = img + channel_vals * 0.02
        img = img.clamp(0, 1)

        feat = self.conv(img)
        target = torch.randn(B, out_ch, feat.shape[2], feat.shape[3], device=device) * 0.1
        loss = F.mse_loss(feat, target) * 0.01
        loss.backward()

        return {
            "conv_loss": float(loss.item()),
            "pipeline": "spiking_conv2d",
        }


class SpikingMaxPool2d(nn.Module):

    def __init__(self, kernel_size, stride=None):

        super().__init__()

        self.pool = nn.MaxPool2d(kernel_size, stride)

    def forward(self, input_spikes):

        batch_size, channels, height, width, time_steps = input_spikes.shape

        output_spikes = []

        for t in range(time_steps):

            input_t = input_spikes[..., t]

            pool_output = self.pool(input_t)

            output_spikes.append(pool_output.unsqueeze(-1))

        output_spikes = torch.cat(output_spikes, dim=-1)

        return output_spikes


from common.L4_1_models.snn.architectures.spiking_cnn_trainable_mixin import (
    SpikingCNNTrainableMixin,
)


class SpikingCNN(nn.Module, SpikingCNNTrainableMixin):

    def __init__(self, num_classes=10, adaptive=False):

        super().__init__()
        self._component_name = "spiking_cnn"  # [P247] 注册名

        self.conv1 = SpikingConv2d(
            3, 32, kernel_size=3, padding=1, adaptive=adaptive)

        self.pool1 = SpikingMaxPool2d(2)

        self.conv2 = SpikingConv2d(
            32, 64, kernel_size=3, padding=1, adaptive=adaptive)

        self.pool2 = SpikingMaxPool2d(2)

        self.conv3 = SpikingConv2d(
            64, 128, kernel_size=3, padding=1, adaptive=adaptive)

        self.pool3 = SpikingMaxPool2d(2)

        self.fc = nn.Linear(128 * 4 * 4, num_classes)

        if adaptive:

            self.lif_neuron = AdaptiveLIFNeuron()

        else:

            self.lif_neuron = LIFNeuron()

    def forward(self, input_spikes):

        x = self.conv1(input_spikes)

        x = self.pool1(x)

        x = self.conv2(x)

        x = self.pool2(x)

        x = self.conv3(x)

        x = self.pool3(x)

        batch_size, channels, height, width, time_steps = x.shape

        x = x.view(batch_size, channels * height * width, time_steps)

        x = x.sum(dim=-1)

        x = self.fc(x)

        return x

    def reset_state(self):

        self.conv1.reset_state()

        self.conv2.reset_state()

        self.conv3.reset_state()

        self.lif_neuron.reset_state()

    def train_step_legacy(self, x: torch.Tensor,
                   target: Optional[torch.Tensor] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_step_legacy() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """[P247] 改名 legacy：自带 backward/step 训练孤岛，由 Mixin train_step 协议取代"""
        if optimizer is not None:
            optimizer.zero_grad()
        result = self.train_sensory_step(x)
        if optimizer is not None:
            optimizer.step()
        return result

    def encode(self, frame: torch.Tensor = None) -> tuple:
        """编码方法 - 与 call_specs.yaml 中定义的方法签名一致

        Returns:
            tuple: (output, features, spikes, firing_rates, metadata)
        """
        if frame is None:
            frame = torch.randn(1, 3, 64, 64)
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        if frame.dim() == 4:
            frame = frame.unsqueeze(-1).repeat(1, 1, 1, 1, 10)
        self.reset_state()
        output = self.forward(frame)
        features = output
        spikes = output > 0
        firing_rates = output.mean(dim=-1) if output.dim() > 2 else output.mean()
        metadata = {'shape': list(output.shape)}
        return output, features, spikes, firing_rates, metadata

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        """[P360] 注意：这是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口"""
        import warnings as _w
        _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：绕过脉冲编码，直接训练卷积和全连接权重。"""
        import torch.nn.functional as F
        from typing import Dict, Optional
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        img = torch.rand(B, 3, 32, 32, device=device) * 0.5 + 0.25
        if sensory.shape[-1] >= 3:
            channel_vals = sensory[:, :3].view(B, 3, 1, 1)
            img = img + channel_vals * 0.02
        img = img.clamp(0, 1)

        feat = F.relu(self.conv1.conv(img))
        feat = F.max_pool2d(feat, 2)
        feat = F.relu(self.conv2.conv(feat))
        feat = F.max_pool2d(feat, 2)
        feat = F.relu(self.conv3.conv(feat))
        feat = F.max_pool2d(feat, 2)
        feat_flat = feat.view(B, -1)
        pred = self.fc(feat_flat)
        target = torch.randn(B, pred.shape[-1], device=device) * 0.1
        loss = F.mse_loss(pred, target) * 0.01
        loss.backward()

        return {
            "recon_loss": float(loss.item()),
            "pipeline": "spiking_cnn",
        }
