# -*- coding: utf-8 -*-
"""
天道系统 — 阶段选择步骤
================================================
PhaseSelectorStep: 阶段选择步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.phase_selector")
class PhaseSelectorStep(TrainingStep):
    """阶段选择步骤

    根据配置选择当前训练阶段
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行阶段选择"""
        _logger.debug("[PhaseSelectorStep] 选择训练阶段")

        orch = context.orchestrator
        if orch is None:
            context.phase_name = 'core_language'
            context.phase_weights = {'lm_loss': 1.0}
            context.metadata['phase_selected'] = False
            return context

        # 从配置读取 phases 列表
        phases = getattr(orch, '_yaml_config', {}).get('phases', [])
        if not phases:
            phases = [{'name': 'core_language',
                       'loss_weights': {'lm_loss': 1.0}}]

        # 按 round-robin 选择当前阶段
        phase_index = getattr(orch, '_phase_index', 0)
        phase = phases[phase_index % len(phases)]
        phase_name = phase.get('name', 'core_language')
        phase_weights = phase.get('loss_weights', {'lm_loss': 1.0})

        # 更新阶段索引
        orch._phase_index = (phase_index + 1) % len(phases)

        # 存储当前阶段和权重供后续步骤使用
        context.phase_name = phase_name
        context.phase_weights = phase_weights
        orch._current_phase = phase_name
        orch._current_phase_weights = phase_weights

        context.metadata['phase_selected'] = True
        return context
