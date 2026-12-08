# -*- coding: utf-8 -*-
"""
[P512] WiFi CSI 模糊感知 → 多假设 latent 训练组件

WiFi 作为粗粒度电磁感知源（分辨率受带宽锁死，无法做穿透结构反演）。
本组件将 CSI 特征编码为 VAE 式多假设 latent（mu / logvar → 采样 N 个假设），
显式建模不确定性：方差大 → 置信度低，让下游（world_model / 因果推理）始终
知道"自己不知道"，杜绝无验证闭环的"自我清晰化"幻觉堆积。

接口：
- TrainableComponent 协议（继承 BaseTrainableComponent，P373 推荐基类）
- predict_hypotheses(): 输出 n 个假设 latent + 置信度，供因果推理/世界模型消费

参考：TouchEncoder（src/common/L4_1_models/perception/touch/encoder.py，P225/P366）
复用：OmniModalEncoder 的 em_field 电磁模态作为 CSI→tokens 消费通道（未改动）
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent


class WiFiCsiComponent(BaseTrainableComponent):
    """WiFi CSI 多假设编码器 — 模糊感知源的诚实建模

    encoder: CSI特征 → mu/logvar（VAE 式显式不确定性）
    decoder: latent → 重建 CSI（自监督，学习可测部分）
    多假设:  z = mu + eps·exp(0.5·logvar)，可采样 N 次，方差大→置信度低
    """

    _tiandao_meta = {
        "name": "wifi_csi",
        "brain_region": "sensory",
        "brain_function": "感知 — WiFi 电磁场模糊感知（多假设编码）",
        "capabilities": ["wifi_csi_encoding", "multi_hypothesis", "self_supervised_reconstruction"],
        "call_site": "loss_compute",
        "call_method": "__call__",
        "call_interval": 1,
        "priority": 77,
        "pyramid_direction": "up",
        "target_system": "sensory_system",
        "requires": ["em_field"],
    }

    def __init__(self, input_dim: int = 64, latent_dim: int = 128,
                 hidden_dim: int = 256, kl_weight: float = 0.001):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.kl_weight = float(kl_weight)

        # VAE 式编码头：输出 mu / logvar（拼接为 2*latent_dim）
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 2 * self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.input_dim),
            nn.Sigmoid(),
        )

    # ── 编码 / 解码核心 ──

    def encode(self, x: torch.Tensor):
        """编码 CSI 特征 → (mu, logvar)"""
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """从 latent 重建 CSI 特征"""
        return self.decoder(z)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """重参数化采样：z = mu + eps·exp(0.5·logvar)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor):
        """前向：返回 (重建, mu, logvar, z)"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

    # ── 多假设输出（供 world_model / 因果推理消费） ──

    def predict_hypotheses(self, x: torch.Tensor, n: int = 8) -> Dict[str, torch.Tensor]:
        """输出 n 个假设 latent + 置信度（诚实不确定性）

        方差大 → 置信度低，让下游把假设当"待验证的开放问题"而非断言。
        Returns:
            {"mu": (batch, latent), "logvar": (batch, latent),
             "samples": (n, batch, latent), "confidence": (batch,)}
        """
        mu, logvar = self.encode(x)
        samples = torch.stack([self.reparameterize(mu, logvar) for _ in range(int(n))], dim=0)
        uncertainty = torch.exp(logvar).mean(dim=-1)  # (batch,)
        confidence = 1.0 / (1.0 + uncertainty)        # 方差大→置信度低, (0,1)
        return {"mu": mu, "logvar": logvar, "samples": samples, "confidence": confidence}

    # ── TrainableComponent 接口（P373） ──

    def get_component_name(self) -> str:
        return "wifi_csi"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="wifi_csi",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            loss_weight=0.5,
            max_grad_norm=1.0,
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """WiFi CSI 自监督重建步：encode → 采样 → decode → 重建MSE + KL正则"""
        x = batch.get("wifi_csi")
        if x is None:
            x = batch.get("csi")
        if x is None:
            x = batch.get("rf")
        if x is None:
            # [批次D] P0-2 标准键回退：缺 CSI 专用键时退化到 brain_state/latent_state（纯 VAE，无真实硬件依赖）
            x = batch.get("brain_state")
        if x is None:
            x = batch.get("latent_state")
        if x is None:
            raise ValueError("wifi_csi batch 缺少 wifi_csi/csi/rf（或标准键 brain_state/latent_state）")
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # [批次D] 回退键维度对齐：标准键末维可能 != input_dim，切片对齐编码头
        if x.shape[-1] != self.input_dim:
            x = x[..., :self.input_dim]

        recon, mu, logvar, _z = self(x)
        recon_loss = F.mse_loss(recon, x)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total = recon_loss + self.kl_weight * kl_loss

        metrics = {
            "recon_loss": float(recon_loss.detach()),
            "kl_loss": float(kl_loss.detach()),
            "confidence": float((1.0 / (1.0 + logvar.exp().mean(dim=-1))).detach().mean()),
        }
        return TrainStepResult(
            loss=total,
            metrics=metrics,
            auxiliary_losses={"kl": self.kl_weight * kl_loss},
        )
