# -*- coding: utf-8 -*-
"""
视觉重建损失组件 — P345 train_step 损失组件化改造

从 train_step.py M3 视觉重建损失提取：
  - vision_encoder(sensory_context) vs text_emb 的 MSE 对齐
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class VisionReconLoss(LossComponent):
    """视觉重建损失：让视觉编码器输出对齐语言模型 hidden"""

    name = "vision_recon"
    description = "视觉编码器输出与语言模型 hidden 的 MSE 对齐"

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        # 检查输入是否齐全
        if ctx.sensory_context is None:
            return None
        if ctx.model is None or not hasattr(ctx.model, 'layers'):
            return None
        if 'vision_encoder' not in ctx.model.layers:
            return None
        if ctx.hidden is None:
            return None

        try:
            vis_enc = ctx.model.layers['vision_encoder']
            vis_emb = vis_enc(ctx.sensory_context)
            if vis_emb.dim() == 3:
                vis_emb = vis_emb.mean(dim=1)
            text_emb = ctx.hidden.mean(dim=1)
            min_dim = min(vis_emb.shape[-1], text_emb.shape[-1])
            loss = F.mse_loss(vis_emb[:, :min_dim], text_emb[:, :min_dim])
            logger.debug("[VisionRecon] loss=%.4f", loss.item())
            return loss
        except Exception as e:
            logger.warning("[VisionRecon] 计算失败: %s", e)
            return None


# 注册到全局注册表
LossComponentRegistry.register("vision_recon", VisionReconLoss)
