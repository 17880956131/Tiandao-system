# -*- coding: utf-8 -*-
"""
知识图谱自演化损失组件 — P345 train_step 损失组件化改造

从 train_step.py M12 提取：
  - 从输入文本触发知识图谱演化（非梯度路径）
  - 知识一致性损失：隐状态与知识图谱嵌入对齐
  - 多样性：知识嵌入的 L2 范数鼓励知识增长
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class KnowledgeGraphEvolutionLoss(LossComponent):
    """知识图谱自演化：从训练文本提取知识，与模型隐状态对齐"""

    name = "m12_kg_evolution"
    description = "知识图谱自演化（文本触发演化 + 隐状态一致性 + 知识多样性）"

    def __init__(self, weight: float = 0.02, **kwargs):
        super().__init__(weight=weight, **kwargs)
        self._kg_projection = None
        self._kg_embedding = None

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.hidden is None:
            return None
        if not ctx.extension_modules:
            return None

        try:
            kg_ref = ctx.extension_modules.get('knowledge_graph')
            if kg_ref is None:
                return None

            # (a) 从输入文本触发知识图谱演化（非梯度路径）
            if ctx.input_text and isinstance(ctx.input_text, str):
                if hasattr(kg_ref, 'evolve_from_text'):
                    kg_ref.evolve_from_text(ctx.input_text[:2000])

            # (b) 知识一致性损失
            hidden_vec = ctx.hidden.mean(dim=1) if ctx.hidden.dim() == 3 else ctx.hidden
            d_model = hidden_vec.shape[-1]

            # 动态创建知识投影层
            if self._kg_projection is None:
                self._kg_projection = nn.Linear(64, d_model, bias=False).to(ctx.hidden.device)
                nn.init.xavier_uniform_(self._kg_projection.weight)

            # 动态创建知识嵌入
            if self._kg_embedding is None:
                self._kg_embedding = nn.Parameter(torch.randn(64, device=ctx.hidden.device) * 0.02)

            # 知识投影
            kg_proj = self._kg_projection(self._kg_embedding.unsqueeze(0)).squeeze(0)

            # 一致性：模型隐状态与知识嵌入对齐
            kg_consistency = F.mse_loss(
                hidden_vec.mean(dim=0),
                kg_proj.detach()
            )

            # 多样性：知识嵌入的 L2 范数鼓励知识增长
            kg_diversity = -torch.norm(self._kg_embedding, p=2) * 0.01

            loss = kg_consistency + kg_diversity
            logger.debug("[KnowledgeGraphEvolution] loss=%.6f (consistency=%.6f, diversity=%.6f)",
                        loss.item(), kg_consistency.item(), kg_diversity.item())
            return loss
        except Exception as e:
            logger.warning("[KnowledgeGraphEvolution] 计算失败: %s", e)
            return None


LossComponentRegistry.register("m12_kg_evolution", KnowledgeGraphEvolutionLoss)
