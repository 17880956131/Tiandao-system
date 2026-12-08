# -*- coding: utf-8 -*-
"""[P1052-批5] 韵律意图自监督重构 — 共享 conv backbone + 确定性目标码，单例注入。

背景（读源码实测）：
  ProsodyIntentHead（prosody_intent.py）的独立 train_prosody_intent 用 TTS 合成语料
  （非真实能力证据）+ 自带优化器/backward/torch.save；真实 phone_pull 无意图标签，
  无法跑 cross_entropy 分类口径。

本模块改用**无标签自监督**口径（沿用 dream/synaptic 已验证范式）：
  - 共享 ProsodyReconstructionBackbone 由装配器建一次：
      * conv 路径（与 ProsodyIntentHead 同构：3→64 三层 Conv1d + BN + 池化）产出
        韵律潜变量 (B,64)；
      * 由真实 (B,3,T) 经池化 + 共享 Linear + sigmoid>0.5 阈值，**确定性**派生二值
        目标码 (B,K)，无 randn/无标签；
  - ProsodyIntentReconstructionHead 强制注入共享 backbone（None/错误类型 TypeError），
    自带仅 head 级 Linear(64,K) 分类器，预测目标码，BCE 损失；
  - head 只做前向 + 损失，不建优化器、不 backward；
  - 一次前向/一个 loss/一次 backward，全部可训练参数进单 Adam 单 param_group。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))


class ProsodyReconstructionBackbone(nn.Module):
    """共享信号底层（单例）：真实 (B,3,T) -> conv 潜变量 + 确定性目标码。"""

    def __init__(self, hidden_dim: int = 64, n_code: int = 20) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_code = n_code
        # 与 ProsodyIntentHead 同构的 conv 路径
        self.conv_layers = nn.Sequential(
            nn.Conv1d(3, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pooling = nn.AdaptiveAvgPool1d(1)
        # 确定性目标码生成（共享）：真实特征池化 (B,3) -> Linear -> 阈值
        self.code_enc = nn.Linear(3, n_code)

    def latent(self, real_features: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(real_features)
        return self.pooling(x).squeeze(-1)  # (B,hidden)

    def target_code(self, real_features: torch.Tensor) -> torch.Tensor:
        pooled = real_features.mean(dim=2)          # (B,3)
        logits = self.code_enc(pooled)              # (B,n_code)
        return (torch.sigmoid(logits) > 0.5).to(real_features.dtype)

    def forward(self, real_features: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.latent(real_features), self.target_code(real_features)


class ProsodyIntentReconstructionHead(nn.Module):
    """韵律意图自监督重构头：注入共享 backbone，head 级分类器预测确定性目标码。"""

    def __init__(self, backbone: ProsodyReconstructionBackbone,
                 label_smoothing: float = 0.1) -> None:
        super().__init__()
        if not isinstance(backbone, ProsodyReconstructionBackbone):
            raise TypeError(
                "ProsodyIntentReconstructionHead 需注入 "
                "ProsodyReconstructionBackbone，禁止 new 或传 None"
            )
        self.backbone = backbone
        self.label_smoothing = label_smoothing
        self.classifier = nn.Linear(backbone.hidden_dim, backbone.n_code)

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        latent, target = self.backbone(real_features)
        logits = self.classifier(latent)
        # [P1052-根因] label smoothing：硬 0/1 目标向 0.5 软收缩，缓解小样本过自信
        eps = self.label_smoothing
        soft_target = target * (1.0 - eps) + 0.5 * eps
        bce = F.binary_cross_entropy_with_logits(logits, soft_target)
        magnitude = logits.pow(2).mean()
        loss = bce + 0.01 * magnitude
        return {"loss": loss, "bce": bce, "target_mean": target.mean()}

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(real_features)
        loss = out["loss"]
        return loss, {
            "loss": float(loss.item()),
            "bce": float(out["bce"].item()),
            "target_mean": float(out["target_mean"].item()),
        }


class ProsodyIntentReconstruction(nn.Module):
    """双 head 单例容器：两 head 共享同一 backbone，汇总单个 loss。"""

    def __init__(self,
                 heads: List[ProsodyIntentReconstructionHead],
                 backbone: ProsodyReconstructionBackbone) -> None:
        super().__init__()
        if len(heads) != 2:
            raise ValueError("必须恰好装配两个 head")
        if not all(isinstance(h, ProsodyIntentReconstructionHead) for h in heads):
            raise TypeError("heads 必须是 ProsodyIntentReconstructionHead")
        if not all(h.backbone is backbone for h in heads):
            raise ValueError("两 head 必须共享同一 backbone 实例")
        self.heads = nn.ModuleList(heads)
        self.backbone = backbone

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total, info = None, {}
        for head in self.heads:
            loss, meta = head.loss_step(real_features)
            total = loss if total is None else total + loss
            info.update(meta)
        loss = total * 0.5
        info["loss"] = float(loss.item())
        return loss, info


def assemble_prosody_intent_reconstruction(hidden_dim: int = 64, n_code: int = 20
                                           ) -> ProsodyIntentReconstruction:
    """唯一装配入口：backbone 建一次，注入两个 head。"""
    backbone = ProsodyReconstructionBackbone(hidden_dim=hidden_dim, n_code=n_code)
    heads = [ProsodyIntentReconstructionHead(backbone) for _ in range(2)]
    return ProsodyIntentReconstruction(heads, backbone)


def measure_dedup(hidden_dim: int = 64, n_code: int = 20) -> Dict[str, int]:
    """实测去重前后 state_dict 张量数与总参数量（raw 各自 new，dedup 共享 backbone）。"""
    raw_backbones = [
        ProsodyReconstructionBackbone(hidden_dim=hidden_dim, n_code=n_code)
        for _ in range(2)
    ]
    raw_heads = [nn.Linear(hidden_dim, n_code) for _ in range(2)]
    raw_tensors, raw_params = 0, 0
    for m in raw_backbones + raw_heads:
        ps = list(m.parameters())
        raw_tensors += len(ps)
        raw_params += int(sum(p.numel() for p in ps))

    dedup = assemble_prosody_intent_reconstruction(hidden_dim, n_code)
    d_ps = list(dedup.parameters())
    return {
        "raw_tensors": raw_tensors,
        "raw_params": raw_params,
        "dedup_tensors": len(d_ps),
        "dedup_params": int(sum(p.numel() for p in d_ps)),
        "removed_tensors": raw_tensors - len(d_ps),
        "removed_params": raw_params - int(sum(p.numel() for p in d_ps)),
    }
