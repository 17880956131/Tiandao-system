# -*- coding: utf-8 -*-
"""
天道系统 — 初始化检查步骤
================================================
InitCheckStep: 初始化检查步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.init_check")
class InitCheckStep(TrainingStep):
    """初始化检查步骤

    检查训练前的必要条件，确保系统已初始化
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行初始化检查"""
        _logger.debug("[InitCheckStep] 检查初始化状态")

        orch = context.orchestrator
        if orch is None:
            _logger.warning("[InitCheckStep] orchestrator 未设置")
            context.metadata['init_check_passed'] = False
            return context

        # 清除上一步的 hilbert_energy 引用，避免跨步计算图残留
        orch._last_hilbert_energy = None

        # 初始化性能监控
        _monitor = orch._get_perf_monitor()
        context.metadata['perf_monitor'] = _monitor

        # 计算步数
        _step_num = orch.replay.current_step + 1
        context.step_num = _step_num

        if _monitor is not None:
            _monitor.start_step(_step_num)

        # 初始化优化器
        opt = getattr(orch, 'optimizer', None)
        if opt is None:
            import torch
            opt = torch.optim.AdamW(orch.model.parameters(), lr=0.0003)
            orch.optimizer = opt
        context.metadata['optimizer'] = opt

        # 设置模型为训练模式
        for _, obj in getattr(orch, '_trainable_parts', [('model', orch.model)]):
            obj.train()

        # 梯度累积：仅在累积计数器归零时才清零梯度
        _perf_cfg_0 = getattr(orch, '_yaml_config', {}).get('performance', {})
        _grad_accum = max(1, int(_perf_cfg_0.get('gradient_accumulation_steps', 1)))
        context.metadata['grad_accum_steps'] = _grad_accum

        if _grad_accum == 1 or getattr(orch, '_grad_accum_counter', 0) == 0:
            opt.zero_grad()

        context.metadata['init_check_passed'] = True
        return context
