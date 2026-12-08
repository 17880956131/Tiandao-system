# -*- coding: utf-8 -*-
"""
天道自演化 — 引擎调用 Mixin
================================================
SelfEvolvingOrchestratorEngineMixin: 引擎调用阶段

提取自 trainer_step.py（P168 长文件拆分，2026-09-20）
"""
import logging
from typing import Any, Dict, Optional, Tuple

import torch

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorEngineMixin:
    """引擎调用 Mixin

    负责调用统一引擎的各个阶段：
    - sensor_acquire 阶段
    - encode_pre 阶段
    - forward_core 阶段
    """

    def _call_pre_stages(
        self,
        text: str,
        _step_num: int,
        phase_name: str,
    ) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
        """[回退段修复] 感知/编码阶段：sensor_acquire + encode_pre

        拆分原因：forward_core 阶段需要调用方先把语言/全脑前向的 hidden 写进
        _call_state（历史版本顺序为 pre → 前向 → forward_core）。原
        _call_engine_stages 把前向主干删掉后，hidden 无生产者，回退段必崩。

        Returns:
            (_call_state, _mod_vec) 调用状态与意识调制向量
        """
        _call_state = {
            "sensory_context": self._sensory_context,
            "audio_context": self._audio_context,
            "touch_context": getattr(self, '_touch_context', None),
            "input_text": text,
            "step_num": _step_num,
            "phase_name": phase_name,
            "hidden": None,
            "logits": None,
            "consciousness_state": None,
        }
        _mod_vec = None

        # [P0] 运行时调用引擎: sensor_acquire 阶段
        if getattr(self, '_call_orchestrator', None) is not None:
            try:
                self._call_orchestrator.set_step_context(
                    step=_step_num, phase_name=phase_name,
                    compute_aux=getattr(self, '_should_compute_aux', True),
                )
                self._call_orchestrator.execute_stage("sensor_acquire", _call_state)
            except Exception as _e:
                _logger.debug("调用引擎 sensor_acquire 失败: %s", _e)

        # [P0] 运行时调用引擎: encode_pre 阶段
        if getattr(self, '_call_orchestrator', None) is not None:
            try:
                self._call_orchestrator.set_step_context(
                    step=_step_num,
                    phase_name=phase_name,
                    compute_aux=getattr(self, '_should_compute_aux', True),
                )
                self._call_orchestrator.execute_stage("encode_pre", _call_state)
                _mod_vec = _call_state.get("mod_vec")
                # 回退：与历史实现一致，依次从 hilbert_energy / multimodal_feat 取
                if _mod_vec is None:
                    _mod_vec = _call_state.get("hilbert_energy")
                if _mod_vec is None:
                    _mod_vec = _call_state.get("multimodal_feat")
            except Exception as _e:
                _logger.debug("调用引擎 encode_pre 失败: %s", _e)
                _mod_vec = None

        return _call_state, _mod_vec

    def _call_forward_core(self, _call_state: Dict[str, Any]) -> Optional[torch.Tensor]:
        """[回退段修复] forward_core 阶段

        调用方必须先把 hidden / logits / consciousness_state 写入 _call_state，
        forward_core 的 call_specs（deep_transformer / four_head_attention /
        hilbert_space）以 hidden 为输入。

        Returns:
            阶段执行后的 hidden（deep_transformer 等 spec 的产物经调用方融合）
        """
        if getattr(self, '_call_orchestrator', None) is None:
            return _call_state.get("hidden")
        try:
            self._call_orchestrator.set_step_context(
                step=_call_state.get("step_num", 0),
                phase_name=_call_state.get("phase_name", ""),
                compute_aux=getattr(self, '_should_compute_aux', True),
            )
            self._call_orchestrator.execute_stage("forward_core", _call_state)
        except Exception as _e:
            _logger.debug("调用引擎 forward_core 失败: %s", _e)
        return _call_state.get("hidden")

    def _run_inference_stage(
        self,
        call_state: Dict[str, Any],
        step_num: int,
        phase_name: Optional[str] = None,
    ) -> None:
        """[活性修复] 步末驱动 call_specs 的 inference stage（在线生成）。

        设计依据（L2 单循环：训练/推理/感知一体）：系统无独立推理服务消费
        RuntimeCallOrchestrator（RealtimeInferenceService 仅文本生成），生成模型
        的周期在线产出（如 vision_generative_model interval=50 出帧并落盘）
        语义上属于统一主循环的步末阶段，由本方法在训练步末尾调度。

        频率/条件判定完全复用 RuntimeCallOrchestrator + CallSpec.should_call
        （interval/aux_only/requires），本方法不自写任何定时逻辑。

        initial_image 与 encode_pre 同口径，取自真实感知帧
        sensory_context（[B,C,H,W] 相机帧）；无真实图像时诚实跳过并记日志，
        禁止伪造假帧投喂生成模型（L6 禁止回退模拟）。

        Args:
            call_state: 本步调用状态字典（与其他 stage 同一口径）
            step_num: 当前训练步数（1-based）
            phase_name: 当前相位名（缺省用 self._current_phase）
        """
        rco = getattr(self, '_call_orchestrator', None)
        if rco is None or not isinstance(call_state, dict):
            return

        sensory = call_state.get("sensory_context")
        if not (isinstance(sensory, torch.Tensor) and sensory.dim() == 4):
            _logger.debug(
                "inference stage 跳过(step=%s): 无真实感知帧 sensory_context "
                "[B,C,H,W]，实际=%s",
                step_num,
                type(sensory).__name__ if sensory is not None else "None",
            )
            return

        # sensory_tensor 仅在本 stage 内作为 generate 的入参键口径，用完即清，
        # 不改变 aux_post 等其他 stage 既有的 state 契约
        call_state["sensory_tensor"] = sensory
        try:
            rco.set_step_context(
                step=step_num,
                phase_name=phase_name or getattr(self, '_current_phase', 'core_language'),
                compute_aux=getattr(self, '_should_compute_aux', True),
            )
            rco.execute_stage("inference", call_state)
        except Exception as _e:  # noqa: BLE001 — 与其他 stage 同档 L8
            _logger.debug("调用引擎 inference 失败: %s", _e)
        finally:
            call_state.pop("sensory_tensor", None)

    def _compute_dual_cognitive(self, env_concepts, combined_concepts, cog_delta_mean):
        """计算双认知模块的需求并更新概念

        Args:
            env_concepts: 环境概念字典
            combined_concepts: 合并概念字典
            cog_delta_mean: 认知增量均值
        """
        import numpy as _dc_np
        sens_values = list(env_concepts.values())
        sens_1d = _dc_np.array(sens_values, dtype=_dc_np.float32) if sens_values else _dc_np.zeros(32, dtype=_dc_np.float32)
        target_size = 64
        if len(sens_1d) < target_size:
            pad = _dc_np.zeros(target_size - len(sens_1d), dtype=_dc_np.float32)
            sens_1d = _dc_np.concatenate([sens_1d, pad])
        sensory_input = _dc_np.zeros((1, 128, 64, 240), dtype=_dc_np.float32)
        for k_idx, v in enumerate(sens_1d[:64]):
            sensory_input[0, 64:65, k_idx, :128] = float(v) * 0.1

        update_result = self.dual_cognitive.update(sensory_input, cognitive_delta=cog_delta_mean)
        demands = update_result.get('self_demands', []) if isinstance(update_result, dict) else []
        for dem in demands[:5]:
            if hasattr(dem, 'type'):
                d_type = dem.type
                d_cont = getattr(dem, 'content', {})
                d_urgency = float(getattr(dem, 'urgency', 0.5))
                if d_type in ('curiosity', 'explore'):
                    combined_concepts['探索'] = combined_concepts.get('探索', 0) + 0.4 * d_urgency
                elif d_type in ('hunger', 'acquire_data'):
                    combined_concepts['学习'] = combined_concepts.get('学习', 0) + 0.4 * d_urgency
                    combined_concepts['知识'] = combined_concepts.get('知识', 0) + 0.3 * d_urgency
                elif d_type in ('confusion', 'clarify'):
                    combined_concepts['思考'] = combined_concepts.get('思考', 0) + 0.35 * d_urgency
                    combined_concepts['困惑'] = combined_concepts.get('困惑', 0) + 0.25 * d_urgency
                elif d_type in ('reflection', 'integration'):
                    combined_concepts['反思'] = combined_concepts.get('反思', 0) + 0.3 * d_urgency
                    combined_concepts['整合'] = combined_concepts.get('整合', 0) + 0.25 * d_urgency
                elif d_type in ('boredom', 'stimulate'):
                    combined_concepts['变化'] = combined_concepts.get('变化', 0) + 0.2 * d_urgency
                    combined_concepts['新'] = combined_concepts.get('新', 0) + 0.2 * d_urgency
                else:
                    combined_concepts['注意'] = combined_concepts.get('注意', 0) + 0.15 * d_urgency

