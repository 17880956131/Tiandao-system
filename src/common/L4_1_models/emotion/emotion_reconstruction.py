# -*- coding: utf-8 -*-
"""[P1052-批3] 情绪自监督重构 — 共享单例 backbone + 注入式 head + 装配器。

口径（对齐 dream/synaptic/graph 范式）：
  - EmotionSignalBackbone 是可被多头部复用的共享信号底层，装配器只创建一次、注入引用；
    它把真实语音韵律特征 (B,3,T) 确定性池化+投影为信号表征 (B,dim)；
  - AmygdalaEmotionModule（VAD 前向）作为共享底层由装配器建一次、注入，禁止各自 new；
    amygdala.forward 内部 P587 适配会自动把末维对齐到 emotion_dim；
  - EmotionReconstructionHead 构造强制注入 backbone + amygdala（类型不符/None 即 TypeError）；
  - head 只做前向 + 自监督 VAD 损失（目标由真实特征统计确定性派生，与 amygdala Mixin
    同口径），不创建优化器、不 backward；无 randn/无标签/无模拟。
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

from common.L4_1_models.emotion.amygdala import AmygdalaEmotionModule  # noqa: E402


class EmotionSignalBackbone(nn.Module):
    """共享信号底层（单例子模块，[P1052-根因] 降容量）：真实特征 (B,3,T) -> (B,dim)。"""

    def __init__(self, dim: int = 16, dropout: float = 0.3) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(3, dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )

    def forward(self, real_features: torch.Tensor) -> torch.Tensor:
        pooled = real_features.mean(dim=2)   # (B,3)
        return self.proj(pooled)             # (B,dim)


class EmotionReconstructionHead(nn.Module):
    """情绪重构头：注入共享 backbone + amygdala，输出自监督 VAD 损失。"""

    def __init__(self,
                 backbone: EmotionSignalBackbone,
                 amygdala: AmygdalaEmotionModule) -> None:
        super().__init__()
        if not isinstance(backbone, EmotionSignalBackbone):
            raise TypeError(
                "EmotionReconstructionHead 需要注入 EmotionSignalBackbone 实例，"
                "禁止自行 new 或传 None"
            )
        if not isinstance(amygdala, AmygdalaEmotionModule):
            raise TypeError(
                "EmotionReconstructionHead 需要注入 AmygdalaEmotionModule 实例，"
                "禁止自行 new 或传 None"
            )
        self.backbone = backbone
        self.amygdala = amygdala
        self.head_drop = nn.Dropout(0.3)

    @staticmethod
    def _target(real_features: torch.Tensor) -> torch.Tensor:
        """真实特征统计确定性派生 VAD 目标（与 AmygdalaTrainableMixin 同口径）。"""
        s = real_features
        return torch.stack([
            torch.tanh(s.mean(dim=(1, 2))),
            torch.sigmoid(s.std(dim=(1, 2))),
            torch.tanh(s.amax(dim=(1, 2)) - s.amin(dim=(1, 2))),
        ], dim=-1)  # (B,3)

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        signal = self.head_drop(self.backbone(real_features))  # (B,dim)
        vad = self.amygdala(signal)                   # (B,3)
        if vad.dim() == 1:
            vad = vad.unsqueeze(0)
        target = self._target(real_features)          # (B,3)
        loss = F.mse_loss(vad, target)
        return {
            "loss": loss,
            "vad": vad,
            "vad_norm": vad.norm(dim=-1).mean(),
        }

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(real_features)
        loss = out["loss"]
        return loss, {
            "loss": float(loss.item()),
            "vad_norm": float(out["vad_norm"].item()),
        }


def assemble_emotion_reconstruction(dim: int = 16, amygdala_dim: int = 16):
    """唯一装配入口（[P1052-根因] 降容量）：小 backbone + 小 amygdala 各建一次，注入 head。"""
    backbone = EmotionSignalBackbone(dim=dim)
    amygdala = AmygdalaEmotionModule(emotion_dim=amygdala_dim)
    head = EmotionReconstructionHead(backbone, amygdala)
    return head, backbone, amygdala


def build_head_with_backbone(backbone: EmotionSignalBackbone,
                             amygdala: AmygdalaEmotionModule
                             ) -> EmotionReconstructionHead:
    """复用同一 backbone + amygdala 再装配一个 head（验证单例共享）。"""
    return EmotionReconstructionHead(backbone, amygdala)
