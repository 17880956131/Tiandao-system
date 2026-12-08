# -*- coding: utf-8 -*-
"""配置阶段运行器 — 在 start.py 硬编码循环中接入 RuntimeCallOrchestrator

本模块的目标：
- 不破坏原有硬编码训练循环
- 在 --mode=config / auto 时，用 RuntimeCallOrchestrator 执行各阶段
- 保留原有工具函数（_extract_first_tensor, input_adapter）作为辅助
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_logger = logging.getLogger(__name__)


class LossExtractor:
    """从模块输出中提取可训练损失的通用工具"""

    @staticmethod
    def extract_first_tensor(obj: Any) -> Optional[torch.Tensor]:
        """从任意结构中递归提取第一个 Tensor"""
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, (tuple, list)):
            for item in obj:
                r = LossExtractor.extract_first_tensor(item)
                if r is not None:
                    return r
        if isinstance(obj, dict):
            for v in obj.values():
                r = LossExtractor.extract_first_tensor(v)
                if r is not None:
                    return r
        return None

    @classmethod
    def from_result(cls, result: Any) -> Optional[torch.Tensor]:
        """从模块调用结果中提取可训练损失"""
        t = cls.extract_first_tensor(result)
        if t is not None and t.requires_grad and t.numel() > 0:
            # 处理复数张量（FFT等操作），取实部
            if t.is_complex():
                t = t.real
            # 标量直接返回，高维取 mean
            return t if t.ndim == 0 else t.mean()
        return None


class ConfigStageRunner:
    """包装 RuntimeCallOrchestrator，提供配置驱动的阶段执行

    使用方式：
        runner = ConfigStageRunner(orch_ref, call_specs_config)
        for step in range(steps):
            state = runner.build_state(step, sensory_256, sensory_64)
            runner.execute_step(state)
            total_loss = runner.extract_total_loss(state)
            # backward / step
    """

    # 这些键被视为输入/占位符，不作为 fallback 损失来源
    _INPUT_KEYS = {
        "sensory_context",
        "sensory_np",
        "audio_context",
        "touch_context",
        "hidden",
        "hidden_np",
        "hint_vector_256",
        "hint_vector_64",
        "target_tokens",
        "action_dummy",
        "consciousness_wave",
        "lm_loss",
        "world_surprise",
        "step_num",
        "losses",
        "outputs",
        "curiosity_report",
        "env_curiosity_report",
    }

    def __init__(self, orchestrator_ref: Any, call_specs_config: Dict[str, Any]):
        from common.L2_0_tools.connectors.runtime_orchestrator import RuntimeCallOrchestrator
        self._rco = RuntimeCallOrchestrator(call_specs_config, orchestrator_ref)
        self._stages = [
            "sensor_acquire",
            "encode_pre",
            "forward_core",
            "cognitive_post",
            "aux_post",
            "loss_compute",
        ]
        self._step_count = 0
        self._call_specs_config = call_specs_config

    def build_state(
        self,
        step: int,
        sensory_256: torch.Tensor,
        sensory_64: torch.Tensor,
        hint_256: Optional[torch.Tensor] = None,
        hint_64: Optional[torch.Tensor] = None,
        curiosity_report: Optional[Dict[str, Any]] = None,
        input_text: str = "",
    ) -> Dict[str, Any]:
        """构造运行时状态

        同时初始化配置中常见模块所需的占位键，降低因参数缺失导致的调用失败。
        """
        if not isinstance(sensory_256, torch.Tensor):
            sensory_256 = torch.randn(1, 256)
        if not isinstance(sensory_64, torch.Tensor):
            sensory_64 = torch.randn(1, 64)

        hidden = sensory_256.detach().clone()
        hidden64 = sensory_64.detach().clone()
        np_256 = hidden.detach().cpu().numpy()
        np_64 = hidden64.detach().cpu().numpy()

        # 从好奇心报告中提取查询文本/提示
        query_text = input_text
        first_hint = ""
        if curiosity_report:
            query_text = curiosity_report.get("query", input_text)
            hints = curiosity_report.get("first_person_hints", [])
            if hints:
                first_hint = hints[0]

        return {
            "step_num": step,
            "sensory_context": sensory_256,
            "sensory_np": np_256,
            "audio_context": sensory_64,
            "touch_context": sensory_64,
            "hidden": hidden,
            "hidden_np": np_256,
            "deep_hidden": hidden,
            "attended_hidden": hidden,
            "aligned_hidden": hidden,
            "emotional_hidden": hidden,
            "feedback_output": hidden,
            "jepa_encoding": hidden,
            "subspace_projection": hidden64,
            "consciousness_state": None,
            "consciousness_wave": hidden,
            "consciousness_mod_vec": hidden64,
            "coherence_val": 0.5,
            "entropy_val": 0.5,
            "purity_val": 0.5,
            "hilbert_state_vec": hidden,
            "field_energy_state": {},
            "concept_projection": {},
            "visual_feat_np": np_256,
            "text_feat_np": np_256,
            "action_values": hidden64,
            "action_dummy": torch.zeros(1, 16),
            "intention_vec": hidden64,
            "motor_command": hidden64,
            "refined_motor": hidden64,
            "selected_action": hidden64,
            "target_tokens": torch.randint(0, 1000, (1, 8)),
            "logits": hidden,
            "combined_concepts": {},
            "brain_fluid_freq_dict": {},
            "input_text": input_text,
            "curiosity_top_concepts_query": query_text,
            "curiosity_report": curiosity_report,
            "env_curiosity_report": curiosity_report,
            "first_person_hint": first_hint,
            "hint_vector_256": hint_256,
            "hint_vector_64": hint_64,
            "losses": {},
            "outputs": {},
            "lm_loss": torch.tensor(0.0),
            "world_surprise": torch.tensor(0.0),
        }

    def execute_step(
        self, state: Dict[str, Any], compute_aux: bool = True, phase_name: str = "core_language"
    ) -> Dict[str, Any]:
        """按配置执行一个训练步的所有阶段"""
        self._step_count = state.get("step_num", 0)
        self._rco.set_step_context(self._step_count, phase_name, compute_aux)

        executed_modules: List[str] = []
        for stage in self._stages:
            try:
                stage_modules = self._rco.get_active_modules_at_stage(stage)
                before_keys = set(state.keys())
                self._rco.execute_stage(stage, state)
                after_keys = set(state.keys())
                new_keys = after_keys - before_keys
                executed_modules.append(f"{stage}({len(stage_modules)})")
                if new_keys:
                    _logger.debug("阶段 %s 新增状态键: %s", stage, ", ".join(new_keys))
            except Exception as e:
                _logger.info("阶段 %s 执行异常: %s", stage, e)

        _logger.info("配置驱动 step=%d 执行阶段: %s", self._step_count, " -> ".join(executed_modules))
        return state

    def extract_total_loss(self, state: Dict[str, Any]) -> tuple[Optional[torch.Tensor], Dict[str, float]]:
        """从 state 中提取总损失及明细

        返回 (total_loss, loss_sources)。loss_sources 记录每个贡献项的标量值，
        用于日志展示，避免只显示零值的 lm_loss 等占位符。
        """
        total: Optional[torch.Tensor] = None
        sources: Dict[str, float] = {}

        def _add(name: str, t: torch.Tensor) -> None:
            nonlocal total
            # 处理复数张量（FFT等操作会产生complex），取实部
            if t.is_complex():
                t = t.real
            # 确保是标量
            if t.numel() > 1:
                t = t.mean()
            scalar = float(t.detach().cpu().item())
            total = t if total is None else total + t
            sources[name] = sources.get(name, 0.0) + scalar

        # 1. 显式 loss 字段
        for key, val in list(state.items()):
            if "loss" in key.lower() and isinstance(val, torch.Tensor):
                t = LossExtractor.from_result(val)
                if t is not None:
                    _add(key, t)

        # 2. outputs / losses 子字典
        for container_key in ("losses", "outputs"):
            container = state.get(container_key, {})
            if isinstance(container, dict):
                for key, val in container.items():
                    if "loss" in key.lower() or container_key == "losses":
                        t = LossExtractor.from_result(val)
                        if t is not None:
                            _add(f"{container_key}.{key}", t)

        # 3. 兜底：从任何带梯度的输出张量构造损失（兼容硬编码遍历行为）
        fallback_candidates: List[str] = []
        if total is None:
            for key, val in list(state.items()):
                if key in self._INPUT_KEYS:
                    continue
                t = LossExtractor.extract_first_tensor(val)
                if t is not None and t.numel() > 0:
                    fallback_candidates.append(f"{key}(shape={list(t.shape)}, grad={t.requires_grad})")
                    if t.requires_grad:
                        _add(key, t.mean())

        if fallback_candidates:
            _logger.info("配置驱动兜底候选: %s", "; ".join(fallback_candidates[:10]))
        if total is not None and sources:
            _logger.info("配置驱动损失来源: %s", ", ".join(f"{n}={v:.4f}" for n, v in sources.items()))
        return total, sources

    def extract_step_losses(self, state: Dict[str, Any]) -> Dict[str, float]:
        """提取用于日志展示的损失键值（与 extract_total_loss 保持一致）"""
        _, sources = self.extract_total_loss(state)
        return sources

    def get_stage_modules(self, stage: str) -> List[str]:
        """获取某阶段计划调用的模块名"""
        return self._rco.get_active_modules_at_stage(stage)

    def get_all_module_keys(self) -> List[str]:
        """获取配置中注册的所有模块名"""
        return self._rco.get_all_module_keys()
