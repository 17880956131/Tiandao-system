# -*- coding: utf-8 -*-
"""[P1052-批4] SNN 处理器双角色单例重构 — 收口 processor.py 的重复控制器实例化。

背景（隔离子进程实测，见 tmp/p1052b4_inventory.json）：
  SNNProcessor.__init__ 同时 new 了 SynapticPlasticityController() 与 STDPLearning()，
  而 STDPLearning 是 SynapticPlasticityController 的模块尾别名——同一 10002 参数
  控制器类被各自实例化两次（same_object=False，合计 20004 参数 / 6 张量），其中
  stdp_learning 在 processor 内从不被调用，是纯重复底层。

本模块口径（沿用 dream/synaptic 已验证范式）：
  - 共享 PlasticitySignalBackbone 与 SynapticPlasticityController 由装配器各建一次；
  - 两个角色头（synaptic_plasticity / stdp_learning）强制注入同一 backbone+controller
    引用，禁止各自 new，注入 None / 错误类型直接 TypeError；
  - 角色头只做前向 + 自监督稳态损失，不建优化器、不 backward；
  - 一次前向得到两个角色损失，汇总为单个 loss、由外部统一 backward、单 Adam。

去重量化（n_pre=n_post=100，对齐 processor 默认控制器）由 measure_dedup() 实测。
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

from common.L4_1_models.snn.learning.synaptic_plasticity import (  # noqa: E402
    SynapticPlasticityController,
)
from common.L4_1_models.snn.learning.synaptic_reconstruction import (  # noqa: E402
    PlasticitySignalBackbone,
)

ROLE_SYNAPTIC = "synaptic_plasticity"
ROLE_STDP = "stdp_learning"


class SNNProcessorRoleHead(nn.Module):
    """处理器内一个消费者角色：注入共享 backbone + controller，输出稳态损失。"""

    def __init__(self,
                 role_name: str,
                 backbone: PlasticitySignalBackbone,
                 controller: SynapticPlasticityController) -> None:
        super().__init__()
        if role_name not in (ROLE_SYNAPTIC, ROLE_STDP):
            raise ValueError(f"未知角色名: {role_name}")
        if not isinstance(backbone, PlasticitySignalBackbone):
            raise TypeError(
                f"{role_name} 需注入 PlasticitySignalBackbone，禁止 new 或传 None"
            )
        if not isinstance(controller, SynapticPlasticityController):
            raise TypeError(
                f"{role_name} 需注入 SynapticPlasticityController，禁止 new 或传 None"
            )
        self.role_name = role_name
        self.backbone = backbone
        self.controller = controller

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        pre_spikes, post_spikes = self.backbone(real_features)
        new_weights = self.controller(pre_spikes, post_spikes)
        base = self.controller.weights.unsqueeze(0).expand_as(new_weights)
        stability = F.mse_loss(new_weights, base)
        magnitude = new_weights.pow(2).mean()
        loss = stability + 0.01 * magnitude
        return {
            "loss": loss,
            "mean_weight": new_weights.mean(),
            "update_norm": (new_weights - base).norm(),
        }


class SNNProcessorReconstruction(nn.Module):
    """双角色单例容器：两角色头共享同一 backbone+controller，汇总单个 loss。"""

    def __init__(self,
                 heads: List[SNNProcessorRoleHead],
                 backbone: PlasticitySignalBackbone,
                 controller: SynapticPlasticityController) -> None:
        super().__init__()
        if len(heads) != 2:
            raise ValueError("必须恰好装配两个角色头")
        if not all(isinstance(h, SNNProcessorRoleHead) for h in heads):
            raise TypeError("heads 必须是 SNNProcessorRoleHead")
        # 共享引用校验：两角色必须指向同一实例
        if not (heads[0].backbone is heads[1].backbone is backbone):
            raise ValueError("两角色必须共享同一 backbone 实例")
        if not (heads[0].controller is heads[1].controller is controller):
            raise ValueError("两角色必须共享同一 controller 实例")
        self.heads = nn.ModuleList(heads)
        self.backbone = backbone
        self.controller = controller

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = None
        info: Dict[str, float] = {}
        for head in self.heads:
            out = head(real_features)
            total = out["loss"] if total is None else total + out["loss"]
            info[f"{head.role_name}_loss"] = float(out["loss"].item())
            info[f"{head.role_name}_update_norm"] = float(out["update_norm"].item())
        loss = total * 0.5  # 两角色等权平均，保持与单角色同量级
        info["loss"] = float(loss.item())
        return loss, info


def assemble_snn_processor_reconstruction(n_pre: int = 100, n_post: int = 100,
                                          t_spike: int = 8
                                          ) -> SNNProcessorReconstruction:
    """唯一装配入口：backbone+controller 各建一次，注入两个角色头。"""
    backbone = PlasticitySignalBackbone(n_pre=n_pre, n_post=n_post, t_spike=t_spike)
    controller = SynapticPlasticityController(n_pre=n_pre, n_post=n_post)
    heads = [
        SNNProcessorRoleHead(ROLE_SYNAPTIC, backbone, controller),
        SNNProcessorRoleHead(ROLE_STDP, backbone, controller),
    ]
    return SNNProcessorReconstruction(heads, backbone, controller)


def measure_dedup(n_pre: int = 100, n_post: int = 100, t_spike: int = 8) -> Dict[str, int]:
    """实测去重前后参数张量数与总参数量（raw=旧 processor 各自 new，dedup=单例共享）。"""
    # raw 反事实：两角色各自一份 backbone + 一份 controller
    raw_backbones = [
        PlasticitySignalBackbone(n_pre=n_pre, n_post=n_post, t_spike=t_spike)
        for _ in range(2)
    ]
    raw_controllers = [
        SynapticPlasticityController(n_pre=n_pre, n_post=n_post) for _ in range(2)
    ]
    raw_tensors, raw_params = 0, 0
    for m in raw_backbones + raw_controllers:
        ps = list(m.parameters())
        raw_tensors += len(ps)
        raw_params += int(sum(p.numel() for p in ps))

    dedup = assemble_snn_processor_reconstruction(n_pre, n_post, t_spike)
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
