# -*- coding: utf-8 -*-
"""
天道系统 — 频率控制步骤
================================================
FrequencyControllerStep: 频率控制步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.frequency_controller")
class FrequencyControllerStep(TrainingStep):
    """频率控制步骤

    控制非核心操作的执行频率，减少 train_step 耗时
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行频率控制"""
        _logger.debug("[FrequencyControllerStep] 频率控制")

        orch = context.orchestrator
        step_num = context.step_num

        # 从配置读取 orchestration 配置
        if orch is not None:
            _orch_cfg = getattr(orch, '_yaml_config', {}).get('orchestration', {})
        else:
            _orch_cfg = {}

        # 使用配置文件中的参数，如果没有则用步骤配置中的默认值
        sensor_interval = max(1, int(_orch_cfg.get('sensor_interval', self.get_param('sensor_interval', 1))))
        checkpoint_interval = max(1, int(_orch_cfg.get('checkpoint_interval', self.get_param('checkpoint_interval', 10))))
        concept_projection_interval = max(1, int(_orch_cfg.get('concept_projection_interval', self.get_param('concept_projection_interval', 3))))
        godel_interval = max(1, int(_orch_cfg.get('godel_interval', self.get_param('godel_interval', 5))))
        hilbert_evolve_interval = max(1, int(_orch_cfg.get('hilbert_evolve_interval', 1)))
        stack_merge_interval = max(1, int(_orch_cfg.get('stack_merge_interval', 10)))

        # 计算执行间隔
        orch_intervals = {
            'sensor': sensor_interval,
            'checkpoint': checkpoint_interval,
            'concept_projection': concept_projection_interval,
            'godel': godel_interval,
            'hilbert_evolve': hilbert_evolve_interval,
            'stack_merge': stack_merge_interval,
        }

        # 计算是否应该执行
        orch_should = {
            'sensor': step_num % sensor_interval == 0,
            'checkpoint': step_num % checkpoint_interval == 0,
            'concept_projection': step_num % concept_projection_interval == 0,
            'godel': step_num % godel_interval == 0,
            'hilbert_evolve': step_num % hilbert_evolve_interval == 0,
            'stack_merge': step_num % stack_merge_interval == 0,
        }

        # 存储到 orchestrator 供后续步骤使用
        if orch is not None:
            orch._orch_intervals = orch_intervals
            orch._orch_should = orch_should

        context.metadata['orch_intervals'] = orch_intervals
        context.metadata['orch_should'] = orch_should
        context.metadata['orch_cfg'] = _orch_cfg

        return context
