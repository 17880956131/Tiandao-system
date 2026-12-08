# -*- coding: utf-8 -*-
"""[P1052] 梦境信号自监督重构 — 共享单例 backbone + 注入式 head + 装配器。

口径（对齐 prosody_reconstruction 范式）：
  - DreamSignalBackbone 是可被多头部复用的共享底层，装配器只创建一次、注入引用；
  - DreamReconstructionHead 构造强制注入 backbone（非 None，否则 TypeError），
    禁止继承后各自 new；
  - head 只做前向 + 自监督损失，不创建优化器、不 backward；
  - 输入 curiosity 由真实音频韵律特征确定性派生（见驱动），无 randn。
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


class DreamSignalBackbone(nn.Module):
    """共享信号底层（单例子模块）：(B,1) curiosity -> (B,dim) 信号表征。"""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.Tanh(),
        )

    def forward(self, curiosity: torch.Tensor) -> torch.Tensor:
        return self.net(curiosity)


class DreamReconstructionHead(nn.Module):
    """梦境重构头（[P1052-根因] 去自指、改数据依赖）：注入共享 backbone，重构真实 exploration。

    旧病根：loss = 1 - sigmoid.mean() 把自输出推向恒 1，无外部目标，必然塌缩。
    新目标（真实数据依赖）：
      - 重构：由 curiosity 经 backbone 的表征解码出真实 exploration (B,3)，MSE；
      - 反塌缩：对 batch 内表征标准差加 hinge，显式惩罚"所有输入输出同一常数"。
    不建优化器、不 backward；目标 exploration 由真实音频确定性派生。
    """

    def __init__(self, backbone: DreamSignalBackbone) -> None:
        super().__init__()
        if not isinstance(backbone, DreamSignalBackbone):
            raise TypeError(
                "DreamReconstructionHead 需要注入 DreamSignalBackbone 实例，"
                "禁止自行 new 或传 None"
            )
        self.backbone = backbone
        dim = backbone.dim
        # [P1052-根因] 降容量：去掉 32+GELU 隐层，单层线性解码，避免小目标过冲
        self.recon_decoder = nn.Linear(dim, 3)

    def forward(self, curiosity: torch.Tensor,
                exploration: torch.Tensor) -> Dict[str, torch.Tensor]:
        signal = self.backbone(curiosity)                 # (B,dim)
        recon = self.recon_decoder(signal)               # (B,3)
        recon_loss = F.mse_loss(recon, exploration)
        # 反塌缩 hinge（尺度匹配，仅在输出 std 塌缩到目标 std 一半以下时受罚，
        # 不强制超过目标，避免过冲）
        t_std = exploration.std(dim=0)
        r_std = recon.std(dim=0)
        var_pen = torch.relu(0.5 * t_std - r_std).mean()
        loss = recon_loss + 0.1 * var_pen
        return {
            "dream_loss": loss,
            "recon": recon,
            "recon_loss": recon_loss,
            "var_pen": var_pen,
        }

    def loss_step(self, curiosity: torch.Tensor,
                  exploration: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(curiosity, exploration)
        loss = out["dream_loss"]
        return loss, {
            "loss": float(loss.item()),
            "recon_loss": float(out["recon_loss"].item()),
            "var_pen": float(out["var_pen"].item()),
            "recon_var": float(out["recon"].var(unbiased=False).item()),
        }


def assemble_dream_reconstruction(dim: int = 64):
    """唯一装配入口：backbone 只创建一次，注入 head。"""
    backbone = DreamSignalBackbone(dim=dim)
    head = DreamReconstructionHead(backbone)
    return head, backbone


def build_head_with_backbone(backbone: DreamSignalBackbone) -> DreamReconstructionHead:
    """复用同一 backbone 再装配一个 head（验证单例共享）。"""
    return DreamReconstructionHead(backbone)
