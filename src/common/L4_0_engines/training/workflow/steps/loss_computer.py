# -*- coding: utf-8 -*-
"""
天道系统 — 损失计算步骤
================================================
LossComputerStep: 损失计算步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.loss_computer")
class LossComputerStep(TrainingStep):
    """损失计算步骤

    计算总损失，包括主损失和辅助损失
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行损失计算"""
        _logger.debug("[LossComputerStep] 计算损失")

        orch = context.orchestrator
        if orch is None:
            context.metadata['loss_computed'] = False
            return context

        import torch

        loss = context.loss
        phase_weights = context.phase_weights

        if loss is None:
            _logger.warning("[LossComputerStep] loss 为空")
            context.metadata['loss_computed'] = False
            return context

        # 主损失
        loss_lang = loss
        sub_losses = {'lm_loss': float(loss_lang.item())}
        loss_total = loss_lang.clone() * float(phase_weights.get('lm_loss', 1.0))

        # [P168] 辅助损失计算已提取到 LossMixin
        try:
            loss_total, sub_losses = orch._compute_auxiliary_losses(
                loss_total=loss_total,
                sub_losses=sub_losses,
                hidden=context.hidden,
                phase_weights=phase_weights,
                _call_state=context.call_state,
                _wb_state=context.wb_state,
                should_compute_aux=context.should_compute_aux,
            )
        except Exception as _e:
            _logger.debug("[LossComputerStep] 辅助损失计算失败: %s", _e)

        # [P0-1 修复] loss_compute阶段移到backward之前
        # 执行多巴胺奖励计算、Godel自指决策等，让模块输出参与梯度回传
        context.call_state["lm_loss"] = float(loss.item())
        context.call_state["loss"] = loss
        context.call_state["loss_total"] = loss_total
        context.call_state["target_tokens"] = context.target

        if getattr(orch, '_call_orchestrator', None) is not None:
            try:
                orch._call_orchestrator.execute_stage("loss_compute", context.call_state)
                # 将loss_compute阶段产生的tensor损失累加到loss_total
                _loss_compute_weight = float(getattr(orch, '_yaml_config', {}).get('training', {}).get('loss_compute_weight', 0.05))
                _aux_loss_keys = [
                    "dopamine_reward", "rpe_loss", "godel_loss",
                    "jepa_loss", "curiosity_loss", "emotion_loss",
                    "thalamus_loss", "basal_ganglia_loss",
                ]
                _aux_loss_keys += list(getattr(orch, '_yaml_config', {}).get('training', {}).get('aux_loss_keys', []))
                for _key in _aux_loss_keys:
                    _val = context.call_state.get(_key)
                    if _val is not None and isinstance(_val, torch.Tensor) and _val.requires_grad:
                        loss_total = loss_total + _loss_compute_weight * torch.abs(_val.mean())
                        sub_losses[_key] = float(_val.mean().item())
            except Exception as _e:
                _logger.debug("调用引擎 loss_compute 失败: %s", _e)

        # 保存到 context
        context.loss_total = loss_total
        context.sub_losses = sub_losses

        context.metadata['loss_computed'] = True
        return context
