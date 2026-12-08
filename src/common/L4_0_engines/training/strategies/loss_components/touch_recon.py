# -*- coding: utf-8 -*-
"""
触觉重建损失组件 — P345 train_step 损失组件化改造

从 train_step.py M6 提取：
  - TouchEncoder(touch_context) → 对齐语言模型 hidden
  - 自动处理 BatchNorm1d 需要 batch_size >= 2 的问题（伪双样本）
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class TouchReconLoss(LossComponent):
    """触觉重建损失：让 TouchEncoder 参与梯度回传，对齐语言 hidden"""

    name = "touch_recon"
    description = "触觉编码器对齐语言 hidden（含 BatchNorm 伪双样本处理）"

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.touch_context is None:
            return None
        if ctx.hidden is None:
            return None

        # 查找触觉编码器
        touch_model = ctx.extension_modules.get('touch_encoder') if ctx.extension_modules else None
        if touch_model is None and ctx.model is not None:
            touch_model = getattr(ctx.model, 'touch_encoder', None)
        if touch_model is None:
            return None
        if not isinstance(touch_model, torch.nn.Module):
            return None

        try:
            touch_in = ctx.touch_context
            # BatchNorm1d 需要 batch_size >= 2，创建伪双样本批次
            if touch_in.size(0) == 1:
                touch_in_batch = torch.cat([touch_in, touch_in], dim=0)
            else:
                touch_in_batch = touch_in

            touch_out = touch_model(touch_in_batch)
            touch_out = touch_out[0:1]  # 只取第一个结果
            min_dim = min(touch_out.shape[-1], ctx.hidden.shape[-1])
            loss = F.mse_loss(
                touch_out[:, :min_dim],
                ctx.hidden.mean(dim=1)[:, :min_dim]
            )
            logger.debug("[TouchRecon] loss=%.4f", loss.item())
            return loss
        except Exception as e:
            logger.warning("[TouchRecon] 计算失败: %s", e)
            return None


LossComponentRegistry.register("touch_recon", TouchReconLoss)
