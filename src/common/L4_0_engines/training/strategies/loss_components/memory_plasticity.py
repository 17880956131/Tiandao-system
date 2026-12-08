# -*- coding: utf-8 -*-
"""
记忆可塑性梯度激活损失组件 — P345 train_step 损失组件化改造

从 train_step.py M7 提取：
  - 海马体参数 L2 正则化（情景记忆编码器）
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class MemoryPlasticityLoss(LossComponent):
    """记忆可塑性梯度激活：让海马体/工作记忆参数参与梯度回传"""

    name = "memory_align"
    description = "海马体参数 L2 正则化（情景记忆编码器）"

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.hidden is None:
            return None
        if not ctx.extension_modules:
            return None

        try:
            loss_mem = torch.tensor(0.0, device=ctx.hidden.device)

            # 海马体参数 L2 正则化
            hippo = ctx.extension_modules.get('hippocampus')
            if hippo is not None and isinstance(hippo, torch.nn.Module):
                for n, p in hippo.named_parameters():
                    if p.requires_grad:
                        loss_mem = loss_mem + (p * p).sum()

            if loss_mem > 0:
                scaled_loss = 1e-4 * loss_mem
                logger.debug("[MemoryPlasticity] loss=%.6f", scaled_loss.item())
                return scaled_loss
            return None
        except Exception as e:
            logger.warning("[MemoryPlasticity] 计算失败: %s", e)
            return None


LossComponentRegistry.register("memory_align", MemoryPlasticityLoss)
