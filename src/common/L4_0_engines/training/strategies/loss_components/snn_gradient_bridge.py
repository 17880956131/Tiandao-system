# -*- coding: utf-8 -*-
"""
SNN 脉冲网络梯度桥损失组件 — P345 train_step 损失组件化改造

从 train_step.py M5 提取：
  - pulse_encoder 全通路对齐语言 hidden
  - SNN 参数 L2 正则化（vision/temporal/generic/spiking 相关参数）
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class SNNGradientBridgeLoss(LossComponent):
    """SNN 脉冲网络梯度桥：让 snn.pulse_encoder + spiking_models 参与梯度回传"""

    name = "snn_align"
    description = "SNN脉冲编码器对齐语言hidden + SNN参数L2正则化"

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.sensory_context is None:
            return None
        if ctx.model is None:
            return None
        if ctx.hidden is None:
            return None

        snn = getattr(ctx.model, 'snn', None)
        if snn is None:
            return None

        try:
            sensory_in = ctx.sensory_context
            # 降采样到 64 维以匹配 PulseEncoder.input_projection
            if sensory_in.dim() == 4:
                pooled = F.adaptive_avg_pool2d(sensory_in, (4, 4))
                sensory_flat = pooled.reshape(1, -1)
            else:
                sensory_flat = sensory_in.reshape(1, -1)

            if sensory_flat.shape[-1] > 64:
                sensory_flat = sensory_flat[:, :64]
            elif sensory_flat.shape[-1] < 64:
                sensory_flat = F.pad(sensory_flat, (0, 64 - sensory_flat.shape[-1]))

            # 脉冲编码器全通路
            if hasattr(snn, 'pulse_encoder'):
                pulse_hidden = snn.pulse_encoder.input_projection(sensory_flat)
                pulse_hidden = snn.pulse_encoder.activation(pulse_hidden)
                pulse_out = snn.pulse_encoder.output_projection(pulse_hidden)
                snn_loss = F.mse_loss(
                    pulse_out.mean(dim=0, keepdim=True),
                    ctx.hidden.mean(dim=1)[:, :pulse_out.shape[-1]]
                )
            else:
                snn_loss = torch.tensor(0.0, device=ctx.hidden.device)

            # SNN 参数 L2 正则化
            snn_reg = torch.tensor(0.0, device=ctx.hidden.device)
            for n, p in snn.named_parameters():
                if p.requires_grad and ('vision' in n or 'temporal' in n or 'generic' in n or 'spiking' in n):
                    snn_reg = snn_reg + (p * p).sum()
            if snn_reg > 0:
                snn_loss = snn_loss + 1e-4 * snn_reg

            logger.debug("[SNNGradientBridge] loss=%.4f", snn_loss.item())
            return snn_loss
        except Exception as e:
            logger.warning("[SNNGradientBridge] 计算失败: %s", e)
            return None


LossComponentRegistry.register("snn_align", SNNGradientBridgeLoss)
