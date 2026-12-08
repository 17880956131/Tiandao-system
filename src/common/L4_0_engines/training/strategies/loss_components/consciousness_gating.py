# -*- coding: utf-8 -*-
"""
意识调制门控正则化损失组件 — P345 train_step 损失组件化改造

从 train_step.py M11 提取：
  - L2 权重正则化：防止门控权重过大
  - 稀疏性正则化：鼓励调制向量稀疏
  - 多样性正则化：鼓励调制向量各维度差异大
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class ConsciousnessGatingLoss(LossComponent):
    """意识调制门控正则化：保持调制的稀疏性和稳定性"""

    name = "m11_consciousness_reg"
    description = "意识调制门控正则化（L2权重 + 稀疏性 + 多样性）"

    def __init__(self, weight: float = 0.001, **kwargs):
        super().__init__(weight=weight, **kwargs)

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.consciousness_mod_loss is None:
            return None

        try:
            mod_data = ctx.consciousness_mod_loss
            gate_w = mod_data.get('gate_weight')
            mod_vec = mod_data.get('mod_vec')

            if gate_w is None or mod_vec is None:
                return None

            # (a) L2 权重正则化
            gate_l2 = torch.norm(gate_w, p=2)

            # (b) 稀疏性正则化
            mod_sparse = torch.norm(mod_vec, p=1) / mod_vec.numel()

            # (c) 多样性正则化
            mod_std = torch.std(mod_vec)
            mod_diversity = 1.0 - mod_std

            loss = 0.5 * gate_l2 + 1.0 * mod_sparse + 0.3 * mod_diversity
            logger.debug("[ConsciousnessGating] loss=%.6f (L2=%.6f, sparse=%.6f, div=%.6f)",
                        loss.item(), gate_l2.item(), mod_sparse.item(), mod_diversity.item())
            return loss
        except Exception as e:
            logger.warning("[ConsciousnessGating] 计算失败: %s", e)
            return None


LossComponentRegistry.register("m11_consciousness_reg", ConsciousnessGatingLoss)
