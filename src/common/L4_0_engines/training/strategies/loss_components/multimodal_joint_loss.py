# -*- coding: utf-8 -*-
"""
多模态联合损失 — LossComponent 训练侧适配（P608B 断点收口）
================================================================

把 `MultimodalJointLoss`（普通 nn.Module，forward -> (total_loss, loss_dict)）
适配成 P345 组件化损失框架要求的 `LossComponent`（compute(LossContext) -> Tensor|None），
使 unified_training.yaml `consciousness_training.loss_components.multimodal_joint_loss`
声明段可被训练引擎真实消费（加载/装配级，不触发长训）。

[P608B] 训练侧适配
创建日期：2026-10-12
"""
from __future__ import annotations

import logging
from typing import Optional

import torch

from .base import LossComponent, LossContext, LossComponentRegistry
from common.L4_0_engines.training.multimodal_joint_loss import MultimodalJointLoss

logger = logging.getLogger("LossComponents")


class MultimodalJointLossComponent(LossComponent):
    """多模态联合损失适配器：包装 MultimodalJointLoss.forward

    LossContext -> forward 参数映射：
      - hidden_activations = ctx.hidden           （语言 hidden，稀疏性损失来源）
      - vision_encoded     = ctx.sensory_context  （视觉输入）
      - audio_encoded      = ctx.audio_context    （音频输入）
      - tactile_encoded    = ctx.touch_context    （触觉输入）
      - 其余 forward 参数一律 None
        （MultimodalJointLoss 内部对 None 输入项自动跳过、不累加，属设计内降级）
    """

    name = "multimodal_joint_loss"
    description = "多模态联合损失聚合 — 整合视觉/听觉/触觉重建+语言+模态一致性（MultimodalJointLoss, forward->(loss,dict)）"

    def __init__(self, weight: float = 0.0, enabled: bool = True, **kwargs):
        super().__init__(weight=weight, enabled=enabled, **kwargs)
        # config 从 __init__ kwargs 透传（P363：不硬编码权重），缺省空 dict 走内部默认权重
        config = kwargs.get("config", {}) or {}
        self._joint_loss = MultimodalJointLoss(config=config)

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        try:
            total_loss, _ = self._joint_loss(
                hidden_activations=ctx.hidden,
                vision_encoded=ctx.sensory_context,
                audio_encoded=ctx.audio_context,
                tactile_encoded=ctx.touch_context,
            )
            # 调用点（trainer_step.py:203）只累加 requires_grad 的张量；
            # 全 None 输入时 total_loss 为无梯度常量，返回 None 表示本步不参与。
            if isinstance(total_loss, torch.Tensor) and total_loss.requires_grad:
                return total_loss
            return None
        except Exception as e:
            logger.warning("[MultimodalJointLossComponent] compute 失败: %s", e)
            return None


# 注册到全局注册表（导入本模块即触发；__init__.py import 本类即生效）
LossComponentRegistry.register("multimodal_joint_loss", MultimodalJointLossComponent)
