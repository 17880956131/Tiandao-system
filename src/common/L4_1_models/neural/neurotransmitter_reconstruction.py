# -*- coding: utf-8 -*-
"""[P1052-批6] 神经递质自监督重构 — 共享信号底层单例 + 确定性调质目标码。

背景（读源码实测）：
  neurotransmitter_systems.py 五个系统（5-HT/Glu/ACh/NE/枕叶）的 train_sensory_step
  已在 P207 去自 backward，本批把最后一个枕叶 backward 也收口；它们的自监督目标均由
  输入统计确定性派生（均值/方差/熵），无 randn 标签。

本模块沿用 dream/synaptic/prosody 已验证范式，给出可在真实 phone_pull 上驱动、带非平凡
state_dict 去重的闭环：
  - 共享 NeurotransmitterSignalBackbone 由装配器建一次：
      * 共享 encoder：真实 (B,3,T) 时间均值 (B,3) -> Linear/Tanh -> 调质潜变量 (B,32)；
      * 目标生成：共享 Linear(3,K) + sigmoid>0.5，由真实特征**确定性**派生二值调质码
        (B,K)，无 randn/无标签；
  - NeurotransmitterReconstructionHead 强制注入共享 backbone（None/错误类型 TypeError），
    自带仅 role 级 Linear(32,K)，预测调质码，BCE 损失；不建优化器、不 backward；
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


class NeurotransmitterSignalBackbone(nn.Module):
    """共享信号底层（单例）：真实 (B,3,T) -> 调质潜变量 + 确定性目标码。"""

    def __init__(self, latent_dim: int = 32, n_code: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_code = n_code
        # 共享 encoder
        self.encoder = nn.Sequential(
            nn.Linear(3, latent_dim),
            nn.Tanh(),
        )
        # 确定性调质目标码生成（共享）
        self.code_enc = nn.Linear(3, n_code)

    def latent(self, real_features: torch.Tensor) -> torch.Tensor:
        pooled = real_features.mean(dim=2)          # (B,3)
        return self.encoder(pooled)                 # (B,latent)

    def target_code(self, real_features: torch.Tensor) -> torch.Tensor:
        pooled = real_features.mean(dim=2)
        logits = self.code_enc(pooled)
        return (torch.sigmoid(logits) > 0.5).to(real_features.dtype)

    def forward(self, real_features: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.latent(real_features), self.target_code(real_features)


class NeurotransmitterReconstructionHead(nn.Module):
    """调质自监督重构头：注入共享 backbone，role 级分类器预测确定性调质码。"""

    def __init__(self, backbone: NeurotransmitterSignalBackbone) -> None:
        super().__init__()
        if not isinstance(backbone, NeurotransmitterSignalBackbone):
            raise TypeError(
                "NeurotransmitterReconstructionHead 需注入 "
                "NeurotransmitterSignalBackbone，禁止 new 或传 None"
            )
        self.backbone = backbone
        self.classifier = nn.Linear(backbone.latent_dim, backbone.n_code)

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        latent, target = self.backbone(real_features)
        logits = self.classifier(latent)
        bce = F.binary_cross_entropy_with_logits(logits, target)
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


class NeurotransmitterReconstruction(nn.Module):
    """双 role 头单例容器：两 head 共享同一 backbone，汇总单个 loss。"""

    def __init__(self,
                 heads: List[NeurotransmitterReconstructionHead],
                 backbone: NeurotransmitterSignalBackbone) -> None:
        super().__init__()
        if len(heads) != 2:
            raise ValueError("必须恰好装配两个 role 头")
        if not all(isinstance(h, NeurotransmitterReconstructionHead) for h in heads):
            raise TypeError("heads 必须是 NeurotransmitterReconstructionHead")
        if not all(h.backbone is backbone for h in heads):
            raise ValueError("两 role 头必须共享同一 backbone 实例")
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


def assemble_neurotransmitter_reconstruction(latent_dim: int = 32, n_code: int = 16
                                             ) -> NeurotransmitterReconstruction:
    """唯一装配入口：backbone 建一次，注入两个 role 头。"""
    backbone = NeurotransmitterSignalBackbone(latent_dim=latent_dim, n_code=n_code)
    heads = [NeurotransmitterReconstructionHead(backbone) for _ in range(2)]
    return NeurotransmitterReconstruction(heads, backbone)


def measure_dedup(latent_dim: int = 32, n_code: int = 16) -> Dict[str, int]:
    """实测去重前后 state_dict 张量数与总参数量（raw 各自 new，dedup 共享 backbone）。"""
    raw_backbones = [
        NeurotransmitterSignalBackbone(latent_dim=latent_dim, n_code=n_code)
        for _ in range(2)
    ]
    raw_heads = [nn.Linear(latent_dim, n_code) for _ in range(2)]
    raw_tensors, raw_params = 0, 0
    for m in raw_backbones + raw_heads:
        ps = list(m.parameters())
        raw_tensors += len(ps)
        raw_params += int(sum(p.numel() for p in ps))

    dedup = assemble_neurotransmitter_reconstruction(latent_dim, n_code)
    d_ps = list(dedup.parameters())
    dedup_params = int(sum(p.numel() for p in d_ps))
    return {
        "raw_tensors": raw_tensors,
        "raw_params": raw_params,
        "dedup_tensors": len(d_ps),
        "dedup_params": dedup_params,
        "removed_tensors": raw_tensors - len(d_ps),
        "removed_params": raw_params - dedup_params,
    }
