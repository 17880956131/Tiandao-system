# -*- coding: utf-8 -*-
"""
感知编解码器自重建损失组件 — P345 train_step 损失组件化改造

从 train_step.py M4 提取：
  - sensory_encoder(sensory_in) → latent → sensory_decoder(latent) → recon
  - recon vs sensory_in 的 MSE 自重建损失
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class SensoryReconLoss(LossComponent):
    """感知编解码器自重建损失：让 sensory_encoder/decoder 参与梯度回传"""

    name = "sensory_recon"
    description = "感知编解码器自重建损失（sensory_encoder → decoder → MSE）"

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.sensory_context is None:
            return None
        if ctx.model is None or not hasattr(ctx.model, 'layers'):
            return None
        if 'sensory_encoder' not in ctx.model.layers or 'sensory_decoder' not in ctx.model.layers:
            return None

        try:
            sensory_in = ctx.sensory_context
            if sensory_in.dim() == 4:
                sensory_flat = sensory_in.reshape(1, -1)
                if hasattr(ctx.model, 'sensory_dim'):
                    target_dim = min(sensory_flat.shape[-1], ctx.model.sensory_dim)
                    sensory_in = sensory_flat[:, :target_dim]
                else:
                    sensory_in = sensory_flat[:, :64]
            else:
                sensory_in = sensory_in.reshape(1, -1)[:, :64]

            latent = ctx.model.layers['sensory_encoder'](sensory_in)
            recon = ctx.model.layers['sensory_decoder'](latent)
            loss = F.mse_loss(recon, sensory_in)
            logger.debug("[SensoryRecon] loss=%.4f", loss.item())
            return loss
        except Exception as e:
            logger.warning("[SensoryRecon] 计算失败: %s", e)
            return None


LossComponentRegistry.register("sensory_recon", SensoryReconLoss)
