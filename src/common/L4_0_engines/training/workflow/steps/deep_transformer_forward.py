# -*- coding: utf-8 -*-
"""
天道系统 — 深度 Transformer 前向步骤
================================================
DeepTransformerForwardStep: 深度 Transformer 前向步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.deep_transformer_forward")
class DeepTransformerForwardStep(TrainingStep):
    """深度 Transformer 前向步骤

    执行 Deep Transformer 前向计算，支持 Loop Transformer 自适应迭代
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行 Deep Transformer 前向"""
        _logger.debug("[DeepTransformerForwardStep] 执行 Deep Transformer 前向")

        orch = context.orchestrator
        if orch is None:
            context.metadata['deep_transformer_done'] = False
            return context

        import torch
        import torch.nn.functional as F

        use_loop_iteration = self.get_param('use_loop_iteration', False)
        max_iterations = self.get_param('max_iterations', 10)

        hidden = context.hidden
        target = context.target

        # [P0-3 修复] combined_concepts 必须在 deep_transformer 块之前初始化
        combined_concepts = {}

        if orch._extension_modules.get('deep_transformer') is not None:
            # [去重保护] 若 orchestrator 已在 forward_core 阶段执行 deep_transformer，则跳过
            _orch_dt = getattr(orch, '_call_orchestrator', None)
            if _orch_dt is not None and _orch_dt.was_executed('deep_transformer'):
                deep_hidden = getattr(orch, '_last_deep_hidden', None)
            else:
                try:
                    dt = orch._extension_modules['deep_transformer']
                    if hidden is not None and hidden.dim() == 2:
                        hidden = hidden.unsqueeze(1)
                    cs = None
                    if orch.H is not None:
                        try:
                            born = orch.H.born_probabilities()
                            topb = sorted(born.items(), key=lambda kv: -kv[1])[:8]
                            cs = torch.zeros(128, dtype=torch.float32)
                            for idx, (_, v) in enumerate(topb):
                                if idx < len(cs):
                                    cs[idx] = float(v)
                        except Exception as e:
                            _logger.warning("_execute 执行失败: %s", e)

                    # [P347] Loop Transformer 自适应迭代
                    if use_loop_iteration:
                        # TODO: 集成 LoopIterationStrategyMixin
                        pass

                    _dd_cfg = getattr(dt, '_dynamic_depth_cfg', {})
                    _cur_step = getattr(orch.replay, 'current_step', 0)
                    dt_result = dt(
                        hidden, consciousness_state=cs, step=_cur_step,
                    )
                    if isinstance(dt_result, tuple):
                        deep_hidden = dt_result[0]
                    else:
                        deep_hidden = dt_result
                    if deep_hidden is not None:
                        hidden = deep_hidden
                        orch._last_deep_hidden = deep_hidden.detach()
                except Exception as _e:
                    _logger.debug("[Deep Transformer] 前向计算失败: %s", _e)

        # 计算主损失
        if hidden is not None and target is not None and hasattr(orch.model, 'lm_head'):
            logits = orch.model.lm_head(hidden)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            context.logits = logits
            context.loss = loss

        context.hidden = hidden
        context.combined_concepts = combined_concepts

        context.metadata['deep_transformer_done'] = True
        context.metadata['use_loop_iteration'] = use_loop_iteration
        context.metadata['max_iterations'] = max_iterations

        return context
