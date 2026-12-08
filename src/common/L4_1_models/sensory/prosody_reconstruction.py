# -*- coding: utf-8 -*-
"""[P1051] 韵律自监督重构 — 真实无标签语音的最小可训练结构。

定位（规则 Q / 规则 R）：
  - tmp/phone_pull 真实录音无意图标签，分类 CrossEntropy 不可用；本模块改用
    自监督重构目标：把真实韵律特征压缩到瓶颈再重建，损失 = 真实特征的重构 MSE；
  - 目标张量来自真实音频经确定性机械层 ProsodyFeatureExtractor 的输出，
    无 randn/模拟/缓存回放；特征在多 epoch 间复用属正常数据集，非合成证据。

参数共享（强制）：
  - ProsodyEncoderBackbone 是可被多头部复用的共享底层；构造头部时必须由装配器
    注入同一实例，头部禁止自行 new（构造参数为必填，传 None 直接报错）；
  - assemble_prosody_reconstruction 为唯一装配入口，backbone 只创建一次。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

# 复用确定性机械层，不重写特征提取
from common.L4_1_models.sensory.prosody_intent import ProsodyFeatureExtractor  # noqa: E402

# pitch 固定归一化尺度（F0 上限约 400Hz），使三个通道都落在 0~1，MSE 量纲平衡
PITCH_SCALE = 400.0
DEFAULT_N_FRAMES = 100
DEFAULT_LATENT_DIM = 16


def normalize_features(feats: torch.Tensor) -> torch.Tensor:
    """(...,3,T) -> (...,3,T)：仅对 pitch 通道做固定 0~1 归一化，其余原样。"""
    out = feats.clone()
    out[..., 0, :] = torch.clamp(out[..., 0, :] / PITCH_SCALE, 0.0, 1.0)
    return out


def denormalize_features(feats: torch.Tensor) -> torch.Tensor:
    """normalize_features 的逆变换（pitch 通道乘回 Hz）。"""
    out = feats.clone()
    out[..., 0, :] = out[..., 0, :] * PITCH_SCALE
    return out


class ProsodyEncoderBackbone(nn.Module):
    """共享编码器底层（单例子模块）：(B,3,T) -> (B,latent,T)。

    本身无状态配置差异，设计为被装配器创建一次、注入多个头部复用，
    禁止各头部继承后各自实例化。
    """

    def __init__(self, latent_dim: int = DEFAULT_LATENT_DIM) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, latent_dim, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProsodyReconstructionHead(nn.Module):
    """韵律重构头部：注入共享 backbone + 自带解码器，重建 (B,3,T)。

    构造约束：backbone 必须外部注入且非 None，禁止内部自建（规则：参数共享）。
    """

    def __init__(self, backbone: ProsodyEncoderBackbone) -> None:
        super().__init__()
        if not isinstance(backbone, ProsodyEncoderBackbone):
            raise TypeError(
                "ProsodyReconstructionHead 需要注入 ProsodyEncoderBackbone 实例，"
                "禁止自行 new 或传 None"
            )
        self.backbone = backbone
        latent_dim = backbone.latent_dim
        self.decoder = nn.Sequential(
            nn.Conv1d(latent_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 3, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        return self.decoder(z)

    def reconstruction_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        recon = self.forward(x)
        loss = F.mse_loss(recon, x)
        with torch.no_grad():
            mae = torch.mean(torch.abs(recon - x)).item()
        return loss, {"loss": float(loss.item()), "mae": float(mae)}


def assemble_prosody_reconstruction(
    latent_dim: int = DEFAULT_LATENT_DIM,
) -> Tuple[ProsodyReconstructionHead, ProsodyEncoderBackbone]:
    """唯一装配入口：backbone 只创建一次，注入头部；返回 (head, backbone)。"""
    backbone = ProsodyEncoderBackbone(latent_dim=latent_dim)
    head = ProsodyReconstructionHead(backbone)
    return head, backbone


def build_head_with_backbone(
    backbone: ProsodyEncoderBackbone,
) -> ProsodyReconstructionHead:
    """复用既有 backbone 再装配一个头部（用于验证同一实例被多头部共享）。"""
    return ProsodyReconstructionHead(backbone)


def make_feature_extractor(n_frames: int = DEFAULT_N_FRAMES) -> ProsodyFeatureExtractor:
    """数据管线统一的确定性特征提取器。"""
    return ProsodyFeatureExtractor(sample_rate=16000, n_frames=n_frames)
