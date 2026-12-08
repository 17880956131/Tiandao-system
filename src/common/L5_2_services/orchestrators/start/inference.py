# -*- coding: utf-8 -*-
"""
src/common/L5_2_services/orchestrators/start/inference.py — 推理服务模块
======================================================================

[P359] 从 scripts/start.py 拆分出来的推理相关功能：
  - RealtimeInferenceService: 实时推理服务
  - get_inference_service: 获取全局推理服务实例
"""
from __future__ import annotations

import logging
from typing import Optional

_log = logging.getLogger("tiandao.inference")

# 全局实例
_inference_service_instance: Optional["RealtimeInferenceService"] = None


class RealtimeInferenceService:
    """实时推理服务 — 提供在线生成和响应能力"""

    def __init__(self, orch=None, system=None):
        self._orch = orch
        self._system = system
        self._sam = None
        self._last_cognitive_state = None
        self._find_self_assembling_model()

    def _find_self_assembling_model(self):
        """定位 SelfAssemblingModel 实例"""
        if self._system is None:
            return

        # 方式1: system.components
        components = getattr(self._system, 'components', None)
        if components and 'self_assembling_model' in components:
            self._sam = components['self_assembling_model']
            return

        # 方式2: cognitive_system
        if hasattr(self._system, 'cognitive_system'):
            self._sam = getattr(self._system.cognitive_system, 'encoder_self_assembling_model', None)
            if self._sam is not None:
                return

        # 方式3: self_evol_orch
        if hasattr(self._system, 'self_evol_orch'):
            self._sam = getattr(self._system.self_evol_orch, 'model', None)

    def update_cognitive_state(self, state_vec):
        """更新认知状态向量"""
        self._last_cognitive_state = state_vec

    def generate(self, max_tokens: int = 32, temperature: float = 0.7) -> str:
        """从当前认知状态生成文本"""
        if self._sam is None:
            return "[SelfAssemblingModel 未初始化]"

        if not hasattr(self._sam, 'respond_from_cognitive_state'):
            return "[不支持认知状态生成]"

        if self._last_cognitive_state is None:
            import torch
            self._last_cognitive_state = torch.zeros(256, dtype=torch.float32)

        try:
            text = self._sam.respond_from_cognitive_state(
                self._last_cognitive_state,
                max_new_tokens=max_tokens,
                temperature=temperature,
            )
            return text or "(空)"
        except Exception as e:
            return f"[生成错误: {e}]"

    def respond(self, input_text: str, max_tokens: int = 64) -> str:
        """端到端响应: 文本输入 → 认知处理 → 文本输出

        [P490 修复] 原实现 qwen_256=None 硬编码 → 认知状态恒 None（编码路径断）。
        现改为探测模型侧文本编码器（encode/embed_text）；无编码器则保留
        当前认知状态降级（不再覆盖为 None），generate 继续可用。
        """
        if self._sam is None:
            return "[模型未初始化]"

        try:
            # 1. 编码输入文本（模型侧编码器；无则保留当前认知状态）
            encoded = None
            enc = getattr(self._sam, "encode", None) or getattr(self._sam, "embed_text", None)
            if enc is not None:
                try:
                    encoded = enc(input_text)
                except Exception:
                    encoded = None
            if encoded is not None:
                import numpy as np
                if isinstance(encoded, np.ndarray) and encoded.ndim > 1:
                    encoded = encoded.squeeze(0)
                self._last_cognitive_state = encoded

            # 2. 生成响应
            return self.generate(max_tokens=max_tokens)
        except Exception as e:
            return f"[响应错误: {e}]"


def get_inference_service(orch=None, system=None) -> RealtimeInferenceService:
    """获取全局推理服务实例"""
    global _inference_service_instance
    if _inference_service_instance is None:
        _inference_service_instance = RealtimeInferenceService(orch, system)
    return _inference_service_instance
