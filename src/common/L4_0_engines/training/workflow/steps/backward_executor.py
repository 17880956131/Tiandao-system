# -*- coding: utf-8 -*-
"""
天道系统 — 反向传播执行步骤
================================================
BackwardExecutorStep: 反向传播执行步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.backward_executor")
class BackwardExecutorStep(TrainingStep):
    """反向传播执行步骤

    执行反向传播、梯度裁剪、优化器步进
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行反向传播"""
        _logger.debug("[BackwardExecutorStep] 执行反向传播")

        orch = context.orchestrator
        if orch is None:
            context.metadata['backward_done'] = False
            return context

        import torch

        loss_total = context.loss_total
        if loss_total is None:
            _logger.warning("[BackwardExecutorStep] loss_total 为空")
            context.metadata['backward_done'] = False
            return context

        opt = context.metadata.get('optimizer')
        grad_accum_steps = context.metadata.get('grad_accum_steps', 1)

        # AMP 集成：backward + 梯度裁剪 + 优化器步进
        _amp_ctx = orch._get_amp_context()
        if _amp_ctx is not None and _amp_ctx.enabled:
            _amp_ctx.scale_loss(loss_total).backward()
        else:
            loss_total.backward()

        all_params_for_clip = []
        for _, obj in getattr(orch, '_trainable_parts', [('model', orch.model)]):
            all_params_for_clip.extend(list(obj.parameters()))

        # AMP 模式下先反缩放再裁剪梯度
        if _amp_ctx is not None and _amp_ctx.enabled:
            _amp_ctx.unscale_gradients(opt)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params_for_clip, 1.0))

        # 梯度累积：只在累积到指定步数时才执行优化器步进
        orch._grad_accum_counter = getattr(orch, '_grad_accum_counter', 0) + 1
        if orch._grad_accum_counter >= grad_accum_steps:
            if _amp_ctx is not None and _amp_ctx.enabled:
                _amp_ctx.step_optimizer(opt)
            else:
                opt.step()
            opt.zero_grad()
            orch._grad_accum_counter = 0

        if getattr(orch, 'scheduler', None) is not None:
            try:
                orch.scheduler.step()
            except Exception as e:
                _logger.warning("_execute 执行失败: %s", e)

        context.metadata['grad_norm'] = grad_norm
        context.metadata['backward_done'] = True
        return context
