# -*- coding: utf-8 -*-
"""
天道系统 — 核心前向步骤
================================================
CoreForwardStep: 核心前向步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.core_forward")
class CoreForwardStep(TrainingStep):
    """核心前向步骤

    执行模型的核心前向计算
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行核心前向计算"""
        _logger.debug("[CoreForwardStep] 执行核心前向计算")

        orch = context.orchestrator
        if orch is None:
            context.metadata['core_forward_done'] = False
            return context

        text = context.text
        step_num = context.step_num
        phase_name = context.phase_name

        # 初始化 call_state
        _call_state = {
            "sensory_context": orch._sensory_context,
            "audio_context": orch._audio_context,
            "touch_context": orch._touch_context,
            "input_text": text,
            "step_num": step_num,
            "hidden": None,
        }

        # [P0] 运行时调用引擎: sensor_acquire 阶段
        if getattr(orch, '_call_orchestrator', None) is not None:
            try:
                orch._call_orchestrator.set_step_context(
                    step=step_num, phase_name=phase_name,
                    compute_aux=orch._should_compute_aux,
                )
                orch._call_orchestrator.execute_stage("sensor_acquire", _call_state)
            except Exception as _e:
                _logger.debug("调用引擎 sensor_acquire 失败: %s", _e)

        # [P0] 运行时调用引擎: encode_pre 阶段
        if getattr(orch, '_call_orchestrator', None) is not None:
            try:
                orch._call_orchestrator.set_step_context(
                    step=step_num,
                    phase_name=phase_name,
                    compute_aux=orch._should_compute_aux,
                )
                orch._call_orchestrator.execute_stage("encode_pre", _call_state)
            except Exception as _e:
                _logger.debug("调用引擎 encode_pre 失败: %s", _e)

        # [M2] 主前向：优先走全脑认知信息流（BrainSoul.think），失败回退到语言组件模式
        hidden = None
        if getattr(orch, '_call_orchestrator', None) is not None:
            try:
                orch._call_orchestrator.set_step_context(
                    step=step_num,
                    phase_name=phase_name,
                    compute_aux=orch._should_compute_aux,
                )
                orch._call_orchestrator.execute_stage("forward_core", _call_state)
                hidden = _call_state.get("hidden")
            except Exception as _e:
                _logger.debug("调用引擎 forward_core 失败: %s", _e)

        # 如果没有 hidden，回退到语言模型前向
        if hidden is None:
            try:
                x = context.x
                if x is not None:
                    hidden = orch.model(x)
            except Exception as _e:
                _logger.debug("语言模型前向失败: %s", _e)

        # 保存到 context
        context.hidden = hidden
        context.call_state = _call_state

        context.metadata['core_forward_done'] = True
        return context
