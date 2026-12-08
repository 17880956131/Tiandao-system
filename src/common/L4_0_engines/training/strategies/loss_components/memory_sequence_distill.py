# -*- coding: utf-8 -*-
"""
记忆系统序列蒸馏损失组件 — P345 train_step 损失组件化改造

从 train_step.py M10 提取：
  - 语言序列特征 → 投影到海马体维度 → CA3递归 → 序列重建
  - 序列重建损失 + CA3模式补全损失
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class MemorySequenceDistillLoss(LossComponent):
    """记忆系统序列蒸馏：将语言模型序列建模能力扩散到海马体"""

    name = "m10_memory_distill"
    description = "语言→海马体序列蒸馏（序列重建 + CA3模式补全）"

    def __init__(self, weight: float = 0.03, **kwargs):
        super().__init__(weight=weight, **kwargs)
        self._seq_encoder = None
        self._hippo_proj = None

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.hidden is None:
            return None
        if not ctx.extension_modules:
            return None

        hippo = ctx.extension_modules.get('hippocampus')
        if hippo is None or not isinstance(hippo, torch.nn.Module):
            return None

        try:
            # 1. 从语言模型提取序列特征
            lang_seq = ctx.hidden if ctx.hidden.dim() == 3 else ctx.hidden.unsqueeze(0)
            d_model = lang_seq.shape[-1]
            hippo_dim = 16  # 与 ca3_recurrent 维度一致

            # 2. 创建序列编码层（如果不存在）
            if self._seq_encoder is None:
                self._seq_encoder = nn.Sequential(
                    nn.Linear(d_model, hippo_dim),
                    nn.ReLU(),
                    nn.Linear(hippo_dim, d_model),
                ).to(ctx.hidden.device)

            # 3. 序列重建蒸馏
            episodic_summary = lang_seq.mean(dim=1)  # [batch, d_model]

            if episodic_summary.shape[-1] != hippo_dim:
                if self._hippo_proj is None:
                    self._hippo_proj = nn.Linear(d_model, hippo_dim).to(ctx.hidden.device)
                hippo_input = self._hippo_proj(episodic_summary)
            else:
                hippo_input = episodic_summary

            # CA3 递归网络模式补全
            hippo_output = hippo.ca3_recurrent(hippo_input)

            # 序列重建
            reconstructed = self._seq_encoder(lang_seq)

            # 4. 计算蒸馏损失
            recon_loss = F.mse_loss(reconstructed, lang_seq.detach())
            ca3_loss = F.mse_loss(hippo_output, hippo_input.detach())

            loss = recon_loss + 0.5 * ca3_loss
            logger.debug("[MemorySequenceDistill] loss=%.6f (recon=%.6f, ca3=%.6f)",
                        loss.item(), recon_loss.item(), ca3_loss.item())
            return loss
        except Exception as e:
            logger.warning("[MemorySequenceDistill] 计算失败: %s", e)
            return None


LossComponentRegistry.register("m10_memory_distill", MemorySequenceDistillLoss)
