# -*- coding: utf-8 -*-
"""
天道系统 — 后处理步骤
================================================
PostProcessorStep: 后处理步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.post_processor")
class PostProcessorStep(TrainingStep):
    """后处理步骤

    执行训练后的后处理操作：Hilbert 演化、概念投影、Godel 决策、检查点保存等
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行后处理"""
        _logger.debug("[PostProcessorStep] 执行后处理")

        orch = context.orchestrator
        if orch is None:
            context.metadata['post_processing_done'] = False
            return context

        import numpy as np
        import torch

        hilbert_evolve = self.get_param('hilbert_evolve', True)
        concept_projection = self.get_param('concept_projection', True)
        godel_decide = self.get_param('godel_decide', True)
        checkpoint_save = self.get_param('checkpoint_save', True)

        step_num = context.step_num
        loss = context.loss

        # Hilbert 演化
        if hilbert_evolve and orch.H is not None and orch._orch_should.get('hilbert_evolve', True):
            try:
                orch.H.evolve(0.1)
                psi = orch.H._state_vec.clone().cpu().numpy().astype(np.complex128)
                probs = np.abs(psi) ** 2
                sp = float(probs[0])
                if sp > 0.5:
                    psi[0] = psi[0] * 0.85 + 0j
                    nrm = np.linalg.norm(psi)
                    if nrm > 1e-12:
                        orch.H._state_vec = torch.from_numpy(psi / nrm)
                sv = orch.H._state_vec.cpu().numpy()
                nrm = np.linalg.norm(sv)
                if nrm > 1e-12:
                    orch.H._state_vec = torch.from_numpy(sv / nrm)
            except Exception as _e:
                _logger.debug("[PostProcessorStep] Hilbert 演化失败: %s", _e)

        # 概念投影
        if concept_projection and orch.concept_projector is not None and orch.H is not None and not orch._is_module_executed('concept_projector'):
            try:
                if orch._orch_should.get('concept_projection', True):
                    proj_report = orch.concept_projector.run_projection_cycle(orch.H)
            except Exception as _e:
                _logger.debug("[PostProcessorStep] 概念投影失败: %s", _e)

        # [P0] 运行时调用引擎: aux_post 阶段
        if getattr(orch, '_call_orchestrator', None) is not None:
            try:
                context.call_state["combined_concepts"] = context.combined_concepts
                if hasattr(context.hidden, 'detach'):
                    context.call_state["hidden_np"] = context.hidden.detach().cpu().numpy()
                orch._call_orchestrator.execute_stage("aux_post", context.call_state)
            except Exception as _e:
                _logger.debug("调用引擎 aux_post 失败: %s", _e)

        # Godel 决策
        if godel_decide and orch._orch_should.get('godel', True) and getattr(orch, "godel", None) is not None and not orch._is_module_executed('godel_agent'):
            try:
                godel_report = orch.godel.decide_and_update(float(loss.item()), max_actions=2)
            except Exception as _e:
                _logger.debug("[PostProcessorStep] Godel 决策失败: %s", _e)

        # [活性修复] inference stage：步末周期在线生成（视觉生成模型 interval=50
        # 出帧落盘）。复用 orchestrator 统一入口，should_call 判定频率，
        # 无真实相机帧时诚实跳过。
        try:
            orch._run_inference_stage(
                context.call_state, step_num, context.phase_name
            )
        except Exception as _e:
            _logger.debug("[PostProcessorStep] inference stage 失败: %s", _e)

        # 检查点保存
        if checkpoint_save and orch._orch_should.get('checkpoint', True):
            try:
                _use_async = orch._yaml_config.get('orchestration', {}).get('async_checkpoint', False)
                if _use_async:
                    orch.save_checkpoint_async()
                else:
                    orch.save_checkpoint()
            except Exception as _e:
                _logger.debug("[PostProcessorStep] 检查点保存失败: %s", _e)

        # 记录损失历史
        L = float(loss.item())
        orch.replay._recent_losses = getattr(orch.replay, "_recent_losses", [])
        orch.replay._recent_losses.append(L)
        if len(orch.replay._recent_losses) > 20:
            orch.replay._recent_losses = orch.replay._recent_losses[-20:]

        # 日志记录
        sp = float(abs(orch.H._state_vec[0]) ** 2) if orch.H else 0
        ent = float(orch.H.entropy().item()) if orch.H else 0

        orch.replay.log_step(L, orch.model, self_p=sp, entropy=ent,
                            grad_norm=context.metadata.get('grad_norm', 0.0), text=context.text[:40])

        # 内存清理
        loss = None
        hidden = None
        target = None
        logits = None
        combined_concepts = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        context.metadata['post_processing_done'] = True
        context.metadata['hilbert_evolve'] = hilbert_evolve
        context.metadata['concept_projection'] = concept_projection
        context.metadata['godel_decide'] = godel_decide
        context.metadata['checkpoint_save'] = checkpoint_save
        context.metadata['final_loss'] = L
        context.metadata['self_p'] = sp
        context.metadata['entropy'] = ent

        return context
