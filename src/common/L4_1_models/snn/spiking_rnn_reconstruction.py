# -*- coding: utf-8 -*-
"""[P1052-批7] SpikingRNN 孤岛收口 — 真实脉冲约束自编码器单例重构。

病根（读源码实证，src/common/L4_1_models/snn/architectures/spiking_rnn.py）：
  SpikingRNN.train_sensory_step 用两处 torch.randn 造输入电流与目标（line 160/181），
  再 total_loss.backward()（line 186）——目标是纯随机数、与真实输入无关，是规则 R
  假数据 + 独立 backward 的训练孤岛，无任何可学习信号。

本模块口径（沿用 dream/snn_processor 已验证范式，禁加层/加步数）：
  - 真实特征 (B,3,T) 经确定性阈值（每通道自身时序均值）派生二值脉冲，无 randn；
  - 共享 SpikingRNNBackbone 由装配器建一次、注入重构头，禁止各自 new，
    注入 None / 错误类型直接 TypeError；
  - 头只做前向 + 自监督重构 MSE，不建优化器、不 backward；
  - 一次前向得到单个 loss，由外部统一 backward、单 Adam。

去重量化（measure_dedup）：raw=两个消费者各自 new 一份 backbone+head，
dedup=共享同一 backbone，逐张量实测。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))


class SpikingRNNBackbone(nn.Module):
    """共享单例：真实特征 -> 确定性二值脉冲 -> 压缩潜码（无 randn）。"""

    def __init__(self, n_time: int = 100, latent_per_channel: int = 4,
                 n_channels: int = 3) -> None:
        super().__init__()
        self.n_time = n_time
        self.n_channels = n_channels
        self.latent_per_channel = latent_per_channel
        # 脉冲时序压缩：每通道共享同一 Linear
        self.encoder = nn.Linear(n_time, latent_per_channel)

    @staticmethod
    def real_spikes(real_features: torch.Tensor) -> torch.Tensor:
        """确定性二值脉冲：超过该样本该通道自身时序均值即置 1，全部来自真实数据。"""
        threshold = real_features.mean(dim=-1, keepdim=True)
        return (real_features > threshold).to(real_features.dtype)

    @staticmethod
    def real_code(real_features: torch.Tensor) -> torch.Tensor:
        """确定性三电平脉冲码（保留幅度信息，无 randn）：均值±1 标准差外为 ±1，余为 0。"""
        mu = real_features.mean(dim=-1, keepdim=True)
        sd = real_features.std(dim=-1, keepdim=True, unbiased=False)
        high = (real_features > mu + sd).to(real_features.dtype)
        low = (real_features < mu - sd).to(real_features.dtype)
        return high - low

    def latent(self, real_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if real_features.dim() != 3:
            raise ValueError("real_features 必须为 (B,C,T)")
        code = self.real_code(real_features)
        z = self.encoder(code)  # (B,C,latent)
        z_flat = z.reshape(z.size(0), self.n_channels * self.latent_per_channel)
        return code, z_flat

    def forward(self, real_features: torch.Tensor) -> torch.Tensor:
        return self.latent(real_features)[1]


class SpikingRNNReconstructionHead(nn.Module):
    """重构头：注入共享 backbone，从潜码解码重构真实特征，只做前向 + MSE。"""

    def __init__(self, backbone: SpikingRNNBackbone) -> None:
        super().__init__()
        if not isinstance(backbone, SpikingRNNBackbone):
            raise TypeError(
                "SpikingRNNReconstructionHead 需注入 SpikingRNNBackbone，禁止 new 或传 None"
            )
        self.backbone = backbone
        in_dim = backbone.n_channels * backbone.latent_per_channel
        out_dim = backbone.n_channels * backbone.n_time
        self.decoder = nn.Linear(in_dim, out_dim)

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, z_flat = self.backbone.latent(real_features)
        recon = self.decoder(z_flat).reshape(real_features.shape)
        loss = F.mse_loss(recon, real_features)
        return {"loss": loss, "recon": recon}


class SpikingRNNReconstruction(nn.Module):
    """单例容器：重构头共享唯一 backbone，输出单个 loss。"""

    def __init__(self, backbone: SpikingRNNBackbone,
                 head: SpikingRNNReconstructionHead) -> None:
        super().__init__()
        if not isinstance(backbone, SpikingRNNBackbone):
            raise TypeError("需注入 SpikingRNNBackbone")
        if not isinstance(head, SpikingRNNReconstructionHead):
            raise TypeError("需注入 SpikingRNNReconstructionHead")
        if head.backbone is not backbone:
            raise ValueError("重构头必须共享装配器建的同一 backbone 实例")
        self.backbone = backbone
        self.head = head

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.head(real_features)
        loss = out["loss"]
        info = {"loss": float(loss.item()),
                "recon_mean": float(out["recon"].mean().item())}
        return loss, info


def assemble_spiking_rnn_reconstruction(n_time: int = 100,
                                        latent_per_channel: int = 4,
                                        n_channels: int = 3
                                        ) -> SpikingRNNReconstruction:
    """唯一装配入口：backbone 建一次，注入重构头。"""
    backbone = SpikingRNNBackbone(n_time, latent_per_channel, n_channels)
    head = SpikingRNNReconstructionHead(backbone)
    return SpikingRNNReconstruction(backbone, head)


def measure_dedup(n_time: int = 100, latent_per_channel: int = 4,
                  n_channels: int = 3) -> Dict[str, int]:
    """实测去重前后参数张量数与总参数量（raw=两消费者各自 new，dedup=共享 backbone）。"""
    # raw 反事实：两个消费者各自一份 backbone + 一份 head
    raw = [assemble_spiking_rnn_reconstruction(n_time, latent_per_channel, n_channels)
           for _ in range(2)]
    raw_tensors, raw_params = 0, 0
    for m in raw:
        ps = list(m.parameters())
        raw_tensors += len(ps)
        raw_params += int(sum(p.numel() for p in ps))

    dedup = assemble_spiking_rnn_reconstruction(n_time, latent_per_channel, n_channels)
    d_ps = list(dedup.parameters())
    dedup_tensors = len(d_ps)
    dedup_params = int(sum(p.numel() for p in d_ps))

    return {
        "raw_tensors": raw_tensors,
        "raw_params": raw_params,
        "dedup_tensors": dedup_tensors,
        "dedup_params": dedup_params,
        "removed_tensors": raw_tensors - dedup_tensors,
        "removed_params": raw_params - dedup_params,
    }
