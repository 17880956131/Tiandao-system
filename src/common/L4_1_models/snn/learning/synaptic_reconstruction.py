# -*- coding: utf-8 -*-
"""[P1052-批2] 突触可塑性自监督重构 — 共享单例 backbone + 注入式 head + 装配器。

口径（对齐 dream_reconstruction 范式）：
  - PlasticitySignalBackbone 是可被多头部复用的共享信号底层，装配器只创建一次、
    注入引用；它把真实语音韵律特征确定性地编码为二值脉冲（sigmoid 阈值，无 randn）；
  - SynapticPlasticityController（权重矩阵）作为共享底层同样由装配器建一次、注入；
  - SynapticPlasticityHead 构造强制注入 backbone + controller（非 None，否则 TypeError），
    禁止继承后各自 new；
  - head 只做前向 + 自监督稳态损失，不创建优化器、不 backward；
  - 自监督目标：STDP 更新后的新权重相对当前权重保持稳态（stability），并约束权重幅度
    （magnitude），全部由真实脉冲驱动，无标签、无模拟。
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

from common.L4_1_models.snn.learning.synaptic_plasticity import (  # noqa: E402
    SynapticPlasticityController,
)


class PlasticitySignalBackbone(nn.Module):
    """共享信号底层（单例子模块）：真实特征 (B,3,T) -> 确定性二值脉冲。

    时间维自适应池化到 T_spike，通道经共享 Linear 投影后用 sigmoid>0.5 阈值
    生成二值脉冲；阈值确定，无 randn/无随机。
    """

    def __init__(self, n_pre: int = 16, n_post: int = 16, t_spike: int = 8) -> None:
        super().__init__()
        self.n_pre = n_pre
        self.n_post = n_post
        self.t_spike = t_spike
        self.pre_enc = nn.Linear(3, n_pre)
        self.post_enc = nn.Linear(3, n_post)

    @staticmethod
    def _encode(x: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        # x: (B,3,T) -> (B,T,3) -> Linear -> (B,T,N) -> (B,N,T)
        h = proj(x.transpose(1, 2))
        logits = h.transpose(1, 2)
        return (torch.sigmoid(logits) > 0.5).to(x.dtype)

    def forward(self, real_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.adaptive_avg_pool1d(real_features, self.t_spike)  # (B,3,T_spike)
        pre_spikes = self._encode(x, self.pre_enc)    # (B,n_pre,T_spike)
        post_spikes = self._encode(x, self.post_enc)  # (B,n_post,T_spike)
        return pre_spikes, post_spikes


class SynapticPlasticityHead(nn.Module):
    """突触可塑性重构头：注入共享 backbone + controller，输出自监督稳态损失。"""

    def __init__(self,
                 backbone: PlasticitySignalBackbone,
                 controller: SynapticPlasticityController) -> None:
        super().__init__()
        if not isinstance(backbone, PlasticitySignalBackbone):
            raise TypeError(
                "SynapticPlasticityHead 需要注入 PlasticitySignalBackbone 实例，"
                "禁止自行 new 或传 None"
            )
        if not isinstance(controller, SynapticPlasticityController):
            raise TypeError(
                "SynapticPlasticityHead 需要注入 SynapticPlasticityController 实例，"
                "禁止自行 new 或传 None"
            )
        self.backbone = backbone
        self.controller = controller

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        pre_spikes, post_spikes = self.backbone(real_features)
        new_weights = self.controller(pre_spikes, post_spikes)  # (B,n_pre,n_post)
        base = self.controller.weights.unsqueeze(0).expand_as(new_weights)
        stability = F.mse_loss(new_weights, base)
        magnitude = new_weights.pow(2).mean()
        loss = stability + 0.01 * magnitude
        return {
            "loss": loss,
            "mean_weight": new_weights.mean(),
            "update_norm": (new_weights - base).norm(),
        }

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(real_features)
        loss = out["loss"]
        return loss, {
            "loss": float(loss.item()),
            "mean_weight": float(out["mean_weight"].item()),
            "update_norm": float(out["update_norm"].item()),
        }


def assemble_synaptic_reconstruction(n_pre: int = 16, n_post: int = 16,
                                     t_spike: int = 8):
    """唯一装配入口：backbone 与 controller 各创建一次，注入 head。"""
    backbone = PlasticitySignalBackbone(n_pre=n_pre, n_post=n_post, t_spike=t_spike)
    controller = SynapticPlasticityController(n_pre=n_pre, n_post=n_post)
    head = SynapticPlasticityHead(backbone, controller)
    return head, backbone, controller


def build_head_with_backbone(backbone: PlasticitySignalBackbone,
                             controller: SynapticPlasticityController
                             ) -> SynapticPlasticityHead:
    """复用同一 backbone + controller 再装配一个 head（验证单例共享）。"""
    return SynapticPlasticityHead(backbone, controller)
