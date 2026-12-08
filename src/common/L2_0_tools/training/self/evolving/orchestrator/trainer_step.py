# -*- coding: utf-8 -*-
"""
天道自演化架构 — 训练步骤 Mixin
SelfEvolvingOrchestratorStepMixin: train_step, _compute_gradient_coverage, train_batch
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_loss_mixin import SelfEvolvingOrchestratorLossMixin
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_acquisition_mixin import SelfEvolvingOrchestratorAcquisitionMixin
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_engine_mixin import SelfEvolvingOrchestratorEngineMixin
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_text_mixin import SelfEvolvingOrchestratorTextMixin
from common.L2_0_tools.training.self.evolving.orchestrator.trainer_deep_transformer_mixin import SelfEvolvingOrchestratorDeepTransformerMixin
import time
import logging
from collections import OrderedDict as OrdDict
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorStepMixin(SelfEvolvingOrchestratorLossMixin, SelfEvolvingOrchestratorAcquisitionMixin, SelfEvolvingOrchestratorEngineMixin, SelfEvolvingOrchestratorTextMixin, SelfEvolvingOrchestratorDeepTransformerMixin):
    """(P37 审计：项目共61个Orchestrator类。SelfEvolvingOrchestratorStepMixin是从SelfEvolvingOrchestratorTrainerMixin中提取的核心训练步骤Mixin，负责train_step+_compute_gradient_coverage+train_batch，用于控制文件行数。)"""


    def train_step(self, text: str, optimizer=None) -> dict:
        """[v17 合并] 一步统一训练: 4 阶段循环"""
        if not self._initialized:
            self.bootstrap(mode=getattr(self, '_mode', 'language_understanding'))

            self._init_gradient_checkpointing()

        # [健康巡检] 每条真实 step 顶部经周期判定后驱动巡检；到点才巡检，未到点
        # 返回 None。inspector 缺失/异常绝不阻断 train_step（内部已吞异常，再兜底）。
        try:
            _hic = getattr(self, "_health_inspector", None)
            if _hic is not None:
                _hic_step = getattr(getattr(self, "replay", None), "current_step", 0)
                _hic.tick(_hic_step)
        except Exception as _hic_e:
            _logger.debug("[健康巡检] tick 异常（已忽略，不阻断训练）: %s", _hic_e)

        # [P348] 配置化训练流程引擎调度
        # 优先用 P348 工作流引擎，失败则回退到 WholeBrainTrainingEngine 或原逻辑
        _we = getattr(self, "_workflow_engine", None)
        if _we is not None:
            try:
                from common.L4_0_engines.training.workflow.context import TrainingContext
                _ctx = TrainingContext(text=text, step_num=self.replay.current_step + 1, orchestrator=self)
                _result = _we.run(_ctx)
                if _result is not None and 'loss' in _result.metadata:
                    return {
                        'loss': _result.metadata['loss'],
                        'step': self.replay.current_step,
                        'lr': getattr(self, '_current_lr', 0.0),
                    }
            except Exception as _p780e:
                # [P780 B2修复] 原 `except Exception: pass` 静默吞掉 WorkflowEngine.run() 异常
                #   （P779 B2断点）。改为 WARNING 暴露异常类型/消息/traceback尾，保留失败安全
                #   不炸训练——继续走下方 _te.run_unified_step 回退分支。
                _logger.warning(
                    "[P780] WorkflowEngine.run() 异常(B2已暴露, 回退训练引擎): %s: %s",
                    type(_p780e).__name__, str(_p780e)[:200])

        # [Phase 10-补丁8-2] 统一训练引擎调度：core_language 相位统一 e2e
        # （RealtimeTrainingData 真实批次 + 感知反向传播 + checkpoint/世代落盘）
        # 不可用/失败 → 回退本方法原逻辑（L8 优雅降级，不 crash、不递归）
        _te = getattr(self, "_training_engine", None)
        if _te is not None:
            try:
                _r = _te.run_unified_step(text)
                if _r is not None:
                    # [P274] 引擎认知张量 → orchestrator（respond 路径 B 语言树生成使用）
                    _ct_274 = getattr(_te, "_last_cognitive_tensor", None)
                    if _ct_274 is not None:
                        self._last_cognitive_tensor = _ct_274
                    return _r
            except Exception as e:
                _logger.warning("train_step 操作失败: %s", e)

        # 清除上一步的 hilbert_energy 引用，避免跨步计算图残留
        self._last_hilbert_energy = None

        _monitor = self._get_perf_monitor()
        _step_num = self.replay.current_step + 1
        if _monitor is not None:
            _monitor.start_step(_step_num)

        phases = getattr(self, '_yaml_config', {}).get('phases', [])
        if not phases:
            phases = [{'name': 'core_language',
                       'loss_weights': {'lm_loss': 1.0}}]
        phase = phases[self._phase_index % len(phases)]
        phase_name = phase.get('name', 'core_language')
        phase_weights = phase.get('loss_weights', {'lm_loss': 1.0})
        self._phase_index = (self._phase_index + 1) % len(phases)

        # [修复] 存储当前阶段和权重供多模态损失计算使用
        self._current_phase = phase_name
        self._current_phase_weights = phase_weights

        opt = optimizer or getattr(self, 'optimizer', None)
        if opt is None:
            opt = torch.optim.AdamW(self.model.parameters(), lr=0.0003)

        for _, obj in getattr(self, '_trainable_parts', [('model', self.model)]):
            obj.train()

        # 梯度累积：仅在累积计数器归零（上一步刚 step 过）时才清零梯度
        _perf_cfg_0 = getattr(self, '_yaml_config', {}).get('performance', {})
        _grad_accum = max(1, int(_perf_cfg_0.get('gradient_accumulation_steps', 1)))
        if _grad_accum == 1 or getattr(self, '_grad_accum_counter', 0) == 0:
            opt.zero_grad()

        # 编排层频率控制：降低非核心操作执行频率，减少 train_step 耗时
        # 在 train_step 顶部统一读取，供传感器采集/Hilbert/概念投影/哥德尔/存盘等共用
        _orch_cfg = getattr(self, '_yaml_config', {}).get('orchestration', {})
        _cur_step = self.replay.current_step + 1  # 当前步数（1-based）
        self._orch_intervals = {
            'sensor': max(1, int(_orch_cfg.get('sensor_interval', 1))),
            'checkpoint': max(1, int(_orch_cfg.get('checkpoint_interval', 10))),
            'concept_projection': max(1, int(_orch_cfg.get('concept_projection_interval', 3))),
            'godel': max(1, int(_orch_cfg.get('godel_interval', 5))),
            'hilbert_evolve': max(1, int(_orch_cfg.get('hilbert_evolve_interval', 1))),
            'stack_merge': max(1, int(_orch_cfg.get('stack_merge_interval', 10))),
        }
        self._orch_should = {
            'sensor': _cur_step % self._orch_intervals['sensor'] == 0,
            'checkpoint': _cur_step % self._orch_intervals['checkpoint'] == 0,
            'concept_projection': _cur_step % self._orch_intervals['concept_projection'] == 0,
            'godel': _cur_step % self._orch_intervals['godel'] == 0,
            'hilbert_evolve': _cur_step % self._orch_intervals['hilbert_evolve'] == 0,
            'stack_merge': _cur_step % self._orch_intervals['stack_merge'] == 0,
        }

        # [P168] 文本处理已提取到 TextMixin
        x, _text_context = self._prepare_text_and_concepts(
            text=text,
            _cur_step=_cur_step,
            _orch_cfg=_orch_cfg,
            _perf_cfg_0=_perf_cfg_0,
        )
        text_input_tokens = _text_context.get('text_input_tokens')
        extracted_concepts = _text_context.get('extracted_concepts')

        target = x.clone()

        # [P168] 多模态数据采集已提取到 AcquisitionMixin
        self._acquire_multimodal_data(text, x=x, _monitor=_monitor)

        # [回退段修复] 回退段依赖的显式绑定。原实现直接引用这些局部名，
        # 而定义它们的代码块在 P168 拆分时被移走 → NameError。
        should_compute_aux = getattr(self, '_should_compute_aux', True)
        # 桥接/视觉指标默认值（历史实现在函数内初始化为 0.0，随拆分一并丢失）
        bridge_entropy = 0.0
        bridge_coherence = 0.0
        vision_score = 0.0

        # [P748 第2档] AMP 前向 autocast 门控（默认关；enabled=false 时 _amp_cm 为
        #   nullcontext，前向走原 fp32 路径，行为零变化）。门控与 backward/step 共用
        #   _get_amp_context（见 trainer.py，权威文件 amp_governance.yaml）。
        from contextlib import nullcontext as _nullctx
        _amp_ctx_fwd = self._get_amp_context()
        _amp_cm = (_amp_ctx_fwd.autocast()
                   if (_amp_ctx_fwd is not None and getattr(_amp_ctx_fwd, 'enabled', False))
                   else _nullctx())
        with _amp_cm:
            # [回退段修复] 回退段前向主干（恢复 21028ce7 形态）：
            #   pre 阶段 → 语言/全脑前向 → 写回 hidden → forward_core → deep_transformer。
            # 原实现只剩 forward_core 调度，hidden 无生产者、_wb_state 无绑定。
            _call_state, _mod_vec = self._call_pre_stages(
                text=text,
                _step_num=_step_num,
                phase_name=phase_name,
            )

            logits = None
            hidden = None
            loss = None
            _wb_state = None
            _wb_enabled = self._is_whole_brain_training_enabled()
            if _wb_enabled:
                try:
                    logits, hidden, loss, _wb_state = self._whole_brain_forward(
                        x, target,
                        sensory_ctx=self._sensory_context,
                        audio_ctx=self._audio_context,
                        touch_ctx=getattr(self, '_touch_context', None),
                    )
                except Exception as _p1054e:
                    _logger.warning(
                        "[回退段修复] 回退段全脑前向异常，回落语言组件: %s: %s",
                        type(_p1054e).__name__, str(_p1054e)[:200])
                    _wb_enabled = False
                    _wb_state = None
                if logits is None or hidden is None or loss is None:
                    _logger.debug("[回退段修复] 全脑前向产出不全，回落语言组件")
                    _wb_enabled = False
                    _wb_state = None

            if not _wb_enabled:
                # 语言组件独立前向（历史回退路径，hidden 的真实来源）
                logits, hidden = self.model.lm_forward(
                    x,
                    sensory_context=self._sensory_context,
                    audio_context=self._audio_context,
                    consciousness_state=_mod_vec,
                    return_hidden=True,
                )
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), target.reshape(-1))

            # 写回调用状态：forward_core 的 call_specs 以 hidden 为输入
            _call_state["hidden"] = hidden
            _call_state["logits"] = logits
            _call_state["consciousness_state"] = _mod_vec

            combined_concepts = {}
            if not _wb_enabled:
                hidden = self._call_forward_core(_call_state)

                # 保存 hilbert_space 能量输出，用于后续 loss 计算
                _hilbert_energy = _call_state.get("hilbert_updated")
                if _hilbert_energy is not None and isinstance(_hilbert_energy, torch.Tensor):
                    self._last_hilbert_energy = _hilbert_energy

                # [P168] deep_transformer 块已提取到 DeepTransformerMixin
                hidden, loss, combined_concepts, _call_state = self._run_deep_transformer_block(
                    hidden=hidden,
                    target=target,
                    phase_weights=phase_weights,
                    _call_state=_call_state,
                    _wb_state=_wb_state,
                    should_compute_aux=should_compute_aux,
                )
            else:
                # 全脑路径：_whole_brain_forward 已完成 lm_head / 深度特征融合，
                # 不再重复 forward_core 与 deep_transformer（避免二次前向）。
                _hilbert_energy = _call_state.get("hilbert_updated")
                if _hilbert_energy is not None and isinstance(_hilbert_energy, torch.Tensor):
                    self._last_hilbert_energy = _hilbert_energy

            # 全脑模式：从全脑状态中同步 hilbert_energy
            if _wb_state is not None:
                _hilbert_wb = _wb_state.get("hilbert_energy")
                if _hilbert_wb is None:
                    _hilbert_wb = _wb_state.get("hilbert_updated")
                if _hilbert_wb is not None and isinstance(_hilbert_wb, torch.Tensor):
                    self._last_hilbert_energy = _hilbert_wb

        loss_lang = loss
        sub_losses = {'lm_loss': float(loss_lang.item())}
        loss_total = loss_lang.clone() * float(phase_weights.get('lm_loss', 1.0))

        # [P168] 辅助损失计算已提取到 LossMixin
        loss_total, sub_losses = self._compute_auxiliary_losses(
            loss_total=loss_total,
            sub_losses=sub_losses,
            hidden=hidden,
            phase_weights=phase_weights,
            _call_state=_call_state,
            _wb_state=_wb_state,
            should_compute_aux=should_compute_aux,
        )

        # [回退段修复] 组件损失汇总容器必须在使用前定义。原实现定义在 P345 循环
        # 之后，写入即触发 UnboundLocalError，且被下方 broad except 静默吞掉，
        # 组件损失从未真正累加。
        multimodal_losses = {}

        # [P345] 损失组件化调度（并行验证模式：先计算组件损失，暂不替换原逻辑）
        try:
            _loss_components = self._get_loss_components()
            if _loss_components:
                from common.L4_0_engines.training.strategies.loss_components import LossContext
                _loss_ctx = LossContext(
                    hidden=hidden,
                    sensory_context=self._sensory_context,
                    audio_context=self._audio_context,
                    touch_context=getattr(self, '_touch_context', None),
                    model=self.model,
                    current_phase=getattr(self, '_current_phase', ''),
                    should_compute_aux=should_compute_aux,
                    extension_modules=getattr(self, '_extension_modules', {}),
                    consciousness_mod_loss=getattr(self, '_consciousness_mod_loss', None),
                    input_text=getattr(self, '_current_input_text', None),
                )
                for _comp in _loss_components:
                    try:
                        _comp_loss = _comp.compute(_loss_ctx)
                        if _comp_loss is not None and _comp_loss.requires_grad:
                            loss_total = loss_total + _comp.weight * _comp_loss
                            multimodal_losses[_comp.name] = float(_comp_loss.item())
                    except Exception as e:
                        _logger.warning("train_step 操作失败: %s", e)
                _logger.debug("[P345] 组件化损失已累加: %d个组件", len(_loss_components))
        except Exception as _p345e:
            _logger.debug("[P345] 组件化调度异常: %s", _p345e)

        # [M3] 多模态损失计算 (必须在 backward 之前)
        # 容器已在 P345 之前定义（见上）。
        
        # 获取当前阶段的损失权重
        weights = getattr(self, '_current_phase_weights', {})
        
        _logger.debug("[M3] 多模态损失检查: sensory=%s, audio=%s, phase=%s, weights=%s",
                     self._sensory_context is not None,
                     self._audio_context is not None,
                     getattr(self, '_current_phase', 'unknown'),
                     list(weights.keys()))
        
        
        # 存储多模态损失到 sub_losses 以便后续使用
        if multimodal_losses:
            sub_losses.update(multimodal_losses)
            sub_losses['_multimodal_active'] = True
        
        if _monitor is not None:
            _monitor.end_phase()
            _monitor.start_phase("loss_compute")

        # [P0-1 修复] loss_compute阶段移到backward之前
        # 执行多巴胺奖励计算、Godel自指决策等，让模块输出参与梯度回传
        _call_state["lm_loss"] = float(loss.item())
        _call_state["loss"] = loss
        _call_state["loss_total"] = loss_total
        _call_state["target_tokens"] = target
        # [P573续] B类接线迁移配套：仅把真实4D相机帧注入 loss_compute，
        # 供 generative_vision.compute_recon_loss（call_specs vision_model）
        # 在 backward 前算出 vision_recon_loss 并入 loss_total。无真实帧不
        # 注入→该接线参数不足静默跳过，与迁移前（sensory_np 无生产者）行为
        # 一致；与 _run_inference_stage 同一真实帧口径，禁止伪造帧（L6）。
        _sensory_frame = getattr(self, "_sensory_context", None)
        if isinstance(_sensory_frame, torch.Tensor) and _sensory_frame.dim() == 4:
            _call_state["sensory_vision_frame"] = _sensory_frame
        if getattr(self, '_call_orchestrator', None) is not None:
            try:
                self._call_orchestrator.execute_stage("loss_compute", _call_state)
                # 将loss_compute阶段产生的tensor损失累加到loss_total
                _loss_compute_weight = float(getattr(self, '_yaml_config', {}).get('training', {}).get('loss_compute_weight', 0.05))
                _aux_loss_keys = [
                    "dopamine_reward", "rpe_loss", "godel_loss",
                    "jepa_loss", "curiosity_loss", "emotion_loss",
                    "thalamus_loss", "basal_ganglia_loss",
                ]
                _aux_loss_keys += list(getattr(self, '_yaml_config', {}).get('training', {}).get('aux_loss_keys', []))
                for _key in _aux_loss_keys:
                    _val = _call_state.get(_key)
                    if _val is not None and isinstance(_val, torch.Tensor) and _val.requires_grad:
                        loss_total = loss_total + _loss_compute_weight * torch.abs(_val.mean())
                        sub_losses[_key] = float(_val.mean().item())
                        _logger.debug("[aux_loss] %s已加入loss_total, 权重=%.3f", _key, _loss_compute_weight)
                # 自动扫描_call_state中带_loss后缀的tensor（来自cognitive_post等阶段）
                _cog_weight = float(getattr(self, '_yaml_config', {}).get('training', {}).get('cognitive_post_loss_weight', 0.02))
                if _cog_weight > 0:
                    for _key, _val in _call_state.items():
                        if _key.endswith('_loss') and _key not in sub_losses:
                            if isinstance(_val, torch.Tensor) and _val.requires_grad:
                                try:
                                    loss_total = loss_total + _cog_weight * torch.abs(_val.mean())
                                    sub_losses[_key] = float(_val.mean().item())
                                    _logger.debug("[cognitive_post_loss] %s已加入loss_total, 权重=%.3f", _key, _cog_weight)
                                except Exception as e:
                                    _logger.warning("train_step 操作失败: %s", e)
            except Exception as _e:
                _logger.debug("调用引擎 loss_compute 失败: %s", _e)

        # AMP 集成：backward + 梯度裁剪 + 优化器步进
        _amp_ctx = self._get_amp_context()
        if _amp_ctx is not None and _amp_ctx.enabled:
            _amp_ctx.scale_loss(loss_total).backward()
        else:
            loss_total.backward()

        all_params_for_clip = []
        for _, obj in getattr(self, '_trainable_parts', [('model', self.model)]):
            all_params_for_clip.extend(list(obj.parameters()))

        # AMP 模式下先反缩放再裁剪梯度
        if _amp_ctx is not None and _amp_ctx.enabled:
            _amp_ctx.unscale_gradients(opt)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params_for_clip, 1.0))

        # P0-2 梯度诊断：统计每个可训练组件的梯度覆盖率
        # 在 clip 之后、step 之前统计，此时梯度已反缩放且已裁剪
        _grad_diag = None
        _grad_diag_interval = int(_perf_cfg_0.get('gradient_diag_interval', 100))
        if _step_num % _grad_diag_interval == 0 or _step_num <= 2:
            _grad_diag = self._compute_gradient_coverage()
            if _grad_diag is not None:
                _logger.info(
                    "[梯度诊断] step=%d | 覆盖率=%.1f%% (%d/%d) | "
                    "有梯度组件=%d/%d | 无梯度: %s",
                    _step_num,
                    _grad_diag['coverage_pct'],
                    _grad_diag['params_with_grad'],
                    _grad_diag['params_total'],
                    _grad_diag['components_with_grad'],
                    _grad_diag['components_total'],
                    ', '.join(_grad_diag['no_grad_components'][:8]),
                )

        # 梯度累积：只在累积到指定步数时才执行优化器步进
        grad_accum_steps = max(1, int(_perf_cfg_0.get('gradient_accumulation_steps', 1)))
        self._grad_accum_counter = getattr(self, '_grad_accum_counter', 0) + 1
        if self._grad_accum_counter >= grad_accum_steps:
            if _amp_ctx is not None and _amp_ctx.enabled:
                _amp_ctx.step_optimizer(opt)
            else:
                opt.step()
            opt.zero_grad()
            self._grad_accum_counter = 0

        if getattr(self, 'scheduler', None) is not None:
            try:
                self.scheduler.step()
            except Exception as e:
                _logger.warning("train_step 操作失败: %s", e)

        if _monitor is not None:
            _monitor.end_phase()

        if self.H is not None and self._orch_should.get('hilbert_evolve', True):
            self.H.evolve(0.1)
            psi = self.H._state_vec.clone().cpu().numpy().astype(np.complex128)
            probs = np.abs(psi) ** 2
            sp = float(probs[0])
            if sp > 0.5:
                psi[0] = psi[0] * 0.85 + 0j
                nrm = np.linalg.norm(psi)
                if nrm > 1e-12:
                    self.H._state_vec = torch.from_numpy(psi / nrm)
            sv = self.H._state_vec.cpu().numpy()
            nrm = np.linalg.norm(sv)
            if nrm > 1e-12:
                self.H._state_vec = torch.from_numpy(sv / nrm)

        if getattr(self, 'field_energy', None) is not None and self.H is not None and not self._is_module_executed('field_energy'):
            try:
                chip_state = self.field_energy.analyze(
                    self.H._state_vec,
                    self.H._density_mat,
                    self.H._basis,
                    self.H._inv_basis,
                )
            except Exception as e:
                _logger.warning("train_step 操作失败: %s", e)

        if getattr(self, 'concept_projector', None) is not None and self.H is not None and not self._is_module_executed('concept_projector'):
            try:
                if self._orch_should.get('concept_projection', True):
                    proj_report = self.concept_projector.run_projection_cycle(self.H)
            except Exception as e:
                _logger.warning("train_step 操作失败: %s", e)

        L = float(loss.item())
        sp = float(abs(self.H._state_vec[0]) ** 2) if self.H else 0
        ent = float(self.H.entropy().item()) if self.H else 0

        # [P0] 运行时调用引擎: aux_post 阶段
        # 执行海马体编码、小脑修正、梦境探索、自组织心跳等
        if getattr(self, '_call_orchestrator', None) is not None:
            try:
                _call_state["combined_concepts"] = combined_concepts
                if hasattr(hidden, 'detach'):
                    _call_state["hidden_np"] = hidden.detach().cpu().numpy()
                self._call_orchestrator.execute_stage("aux_post", _call_state)
            except Exception as _e:
                _logger.debug("调用引擎 aux_post 失败: %s", _e)

        self.replay._recent_losses = getattr(self.replay, "_recent_losses", [])
        self.replay._recent_losses.append(L)
        if len(self.replay._recent_losses) > 20:
            self.replay._recent_losses = self.replay._recent_losses[-20:]

        _kg_learning = self._get_kg_learning()
        if _kg_learning is not None and text:
            kg_result = _kg_learning.process_training_text(text, step=_step_num)

        if self._orch_should.get('godel', True) and getattr(self, "godel", None) is not None and not self._is_module_executed('godel_agent'):
            try:
                godel_report = self.godel.decide_and_update(L, max_actions=2)
            except Exception as e:
                _logger.warning("train_step 操作失败: %s", e)

        if self._orch_should.get('godel', True):
            self._run_boundary_detection(L, _step_num, ent)

        if self._orch_should.get('checkpoint', True):
            if _monitor is not None:
                _monitor.start_phase("checkpoint_save")
            _use_async = _orch_cfg.get('async_checkpoint', False)
            if _use_async:
                self.save_checkpoint_async()
            else:
                self.save_checkpoint()
            if _monitor is not None:
                _monitor.end_phase()
        if self._orch_should.get('stack_merge', True) and getattr(self, 'stack', None) is not None:
            sd = OrdDict(self.model.state_dict())
            _, stack_report = self.stack.clean_and_merge(sd, strategy="EMA")
            if stack_report.get("merged"):
                _logger.info("权重叠加 #%d: 剪枝%.2f%%, 历史%d份, 策略=%s",
                    stack_report['step'],
                    stack_report.get('pruned_pct', 0),
                    stack_report.get('history_count', 0),
                    stack_report.get('strategy', 'N/A'))

        # [活性修复] inference stage：步末周期在线生成（视觉生成模型 interval=50
        # 出帧并落盘 logs/generated_video/）。频率由 call_specs.should_call 判定，
        # 无真实相机帧时 helper 内部诚实跳过，不伪造帧。
        self._run_inference_stage(_call_state, _step_num, phase_name)

        n_concepts = len(getattr(self.H, '_basis', {})) if self.H else 0
        self.n_concepts = max(self.n_concepts, n_concepts)

        step_count = self.replay.current_step
        if step_count > 10 and self.n_concepts == 0:
            _logger.warning(
                "训练健康警告: 超过10步无概念产出（step=%d, n_concepts=0），检查数据管线",
                step_count,
            )

        self.replay.log_step(L, self.model, self_p=sp, entropy=ent,
                            grad_norm=float(grad_norm), text=text[:40])

        # 结束性能监控步骤，输出瓶颈摘要（每 20 步一次）
        if _monitor is not None:
            _monitor.end_step()
            if _step_num % 20 == 0:
                summary = _monitor.get_bottleneck_summary()
                if summary.get("status") == "ok":
                    advice = summary.get("overall_advice")
                    if advice:
                        _logger.info("[性能] %s", advice)
                    for b in summary.get("bottlenecks", [])[:2]:
                        if b.get("advice"):
                            _logger.info("[性能] %s: %.1fms (%.1f%%) — %s",
                                         b["phase"], b["avg_ms"], b["percentage"], b["advice"])

        # 内存监控（每 50 步一次）
        _mem_monitor = self._get_memory_monitor()
        if _mem_monitor is not None and _step_num % 50 == 0:
            _mem_monitor.set_step(_step_num)
            report = _mem_monitor.get_report()
            leak_status = report["leak_detection"].get("status")
            if leak_status == "leak_detected":
                _logger.warning("[内存] 检测到内存泄漏: %s", report["leak_detection"]["advice"])
            cpu_usage = report["current"].get("cpu_rss_mb", 0)
            _logger.info("[内存] CPU: %.1fMB", cpu_usage)

        # 张量池统计（每 50 步一次）
        _tensor_pool = self._get_tensor_pool()
        if _tensor_pool is not None and _step_num % 50 == 0:
            tp_stats = _tensor_pool.get_stats()
            if tp_stats["hit_rate"] > 0:
                _logger.info("[张量池] 命中率: %.1f%%, 复用次数: %d",
                             tp_stats["hit_rate"] * 100, tp_stats["reuses"])

        # 内存清理：释放本步中间变量，防止内存累积导致OOM
        # 工程标准做法：训练每步结束后清理计算图残留张量
        # 注意：Python 的 locals() 返回副本，修改它不会真正释放局部变量
        # 正确做法：显式将大变量赋值为 None，提前释放引用计数
        loss = None
        hidden = None
        target = None
        logits = None
        combined_concepts = None
        fused = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {"loss": L, "self_p": sp, "entropy": ent, "bridge_entropy": bridge_entropy,
                "bridge_coherence": bridge_coherence, "vision_score": vision_score,
                "step": self.replay.current_step, "n_concepts": self.n_concepts,
                "sub_losses": sub_losses,
                "grad_diag": _grad_diag}


















