# -*- coding: utf-8 -*-
"""
神经递质/脑区梯度桥损失组件 — P345 train_step 损失组件化改造

从 train_step.py M8 提取：
  - 为无梯度的神经递质/脑区组件添加参数 L2 正则化
  - 兼容实数/复数参数
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class NeurotransmitterRegLoss(LossComponent):
    """神经递质/脑区梯度桥：让 serotonin/noradrenaline/motor_cortex 等组件参与梯度回传"""

    name = "m8_grad_bridge"
    description = "神经递质/脑区组件参数 L2 正则化（兼容复数）"

    def __init__(self, weight: float = 0.001, **kwargs):
        super().__init__(weight=weight, **kwargs)
        self._targets = [
            'serotonin_stabilizer', 'noradrenaline_alertness',
            'acetylcholine_arousal', 'motor_cortex', 'amygdala',
            'thalamus', 'basal_ganglia', 'cerebellum_cmac',
            'brain_fluid', 'deep_transformer', 'hilbert_space',
        ]

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if not ctx.extension_modules:
            return None
        if ctx.hidden is None:
            return None

        try:
            loss = torch.tensor(0.0, device=ctx.hidden.device)
            count = 0

            for mod_name in self._targets:
                mod = ctx.extension_modules.get(mod_name)
                if mod is None or not isinstance(mod, torch.nn.Module):
                    continue
                # 参数 L2 正则化（mean 而非 sum，避免大模型主导损失）
                for p in mod.parameters():
                    if p.requires_grad:
                        if p.is_complex():
                            loss = loss + torch.mean(torch.abs(p) ** 2)
                        else:
                            loss = loss + torch.mean(p ** 2)
                        count += 1

            if count > 0:
                loss = self.weight * loss / count
                logger.debug("[NeurotransmitterReg] loss=%.6f (%d个参数)", loss.item(), count)
                return loss
            return None
        except Exception as e:
            logger.warning("[NeurotransmitterReg] 计算失败: %s", e)
            return None


LossComponentRegistry.register("m8_grad_bridge", NeurotransmitterRegLoss)
