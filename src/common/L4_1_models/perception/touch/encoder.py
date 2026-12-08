from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import ComponentTrainConfig, TrainStepResult


class TouchEncoder(nn.Module):
    """触觉编码器 — MLP骨架，从压力/位置/手势构建触觉嵌入，支持自监督重建"""

    _tiandao_meta = {
        "name": "touch_encoder",
        "brain_region": "parietal_lobe",
        "brain_function": "顶叶 — 触觉重建",
        "capabilities": ["touch_encoding", "reconstruction"],
        "call_site": "loss_compute",
        "call_method": "__call__",
        "call_interval": 1,
        "priority": 78,
        "pyramid_direction": "up",
        "target_system": "sensory_system",
        "requires": ["consciousness_bridge_touch"],
    }

    def __init__(self, input_dim: int = 64, hidden_dim: int = 128,
                 output_dim: int = 256, enable_decoder: bool = False):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.enable_decoder = enable_decoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        if enable_decoder:
            self.decoder = nn.Sequential(
                nn.Linear(output_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, input_dim),
                nn.Sigmoid(),
            )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """编码触摸向量为触觉潜在嵌入"""
        return self.encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """从触觉潜在嵌入重建触摸向量（需 enable_decoder=True）"""
        if not self.enable_decoder:
            raise RuntimeError("TouchEncoder 未启用解码器，请设置 enable_decoder=True")
        return self.decoder(latent)

    def forward(self, x: torch.Tensor):
        """前向传播：返回潜在嵌入；若启用解码器则同时返回 (latent, reconstruction)"""
        latent = self.encoder(x)
        if self.enable_decoder:
            recon = self.decoder(latent)
            return latent, recon
        return latent

    # ── TrainableComponent 接口（[P366] 统一训练接入） ──

    def get_component_name(self) -> str:
        return "touch_encoder"

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="touch_encoder",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            loss_weight=1.0,
            max_grad_norm=1.0,
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """触觉自监督重建步：encode → decoder → MSE（不自 backward）"""
        x = batch.get("tactile")
        if x is None:
            x = batch.get("touch")
        if x is None:
            x = batch.get("tactile_features")
        if x is None:
            raise ValueError("触觉 batch 缺少 tactile/touch/tactile_features")
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # [P714] 输入维度投影：批次喂入触觉向量维度 ≠ 编码器 input_dim（如 32 vs 64）时动态投影
        if x.shape[-1] != self.input_dim:
            if not hasattr(self, '_tactile_proj') or self._tactile_proj.in_features != x.shape[-1]:
                self._tactile_proj = nn.Linear(x.shape[-1], self.input_dim, device=x.device)
            x = self._tactile_proj(x)
        latent = self.encoder(x)
        if self.enable_decoder and hasattr(self, 'decoder'):
            recon = self.decoder(latent)
            loss = F.mse_loss(recon, x)
        else:
            # 无解码器时用特征正则化
            loss = latent.pow(2).mean() * 0.001
        metrics = {"recon_loss": float(loss.detach())}
        return TrainStepResult(
            loss=loss,
            metrics=metrics,
            auxiliary_losses={},
        )
