# -*- coding: utf-8 -*-
r"""
语言插件抽象接口 — ILanguagePlugin + SequenceReasoningEngine

四项建议对齐:
  1. 抽象序列推理接口，使 Transformer/CTM/其他序列模型可插拔替换
  2. reason_continuous() 输出连续状态向量（非离散 token），对齐 CTM 连续思维
  3. 认知矩阵可直接消费连续状态，无需 tokenize→embed→decode 往返
  4. 与现有 ITransformerModel + AlgorithmPlugin 体系向下兼容

用法:
  from common.L5_2_services.language.plugin.interface import (
      ILanguagePlugin, SequenceReasoningEngine, create_engine_for_model
  )
  engine = create_engine_for_model(transformer_model)
  result = engine.reason_continuous("苹果是什么颜色", consciousness_state)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from ._types import ContinuousReasoningResult

logger = logging.getLogger("LanguagePlugin")


class ILanguagePlugin(ABC, BaseModule):
    r"""
    语言模型可插拔接口 — CTM/Transformer/LLM 的统一抽象

    设计目标:
      1. 隔离具体序列模型实现（Transformer / CTM / LSTM / ...）
      2. reason_continuous() 是核心方法，输出连续状态轨迹
      3. 认知矩阵直接消费 state_trajectory，跳过 tokenize 步骤

    与现有接口的关系:
      - 扩展 ITransformerModel: 在 generate/encode/decode 之上增加连续推理
      - 兼容 AlgorithmPlugin: 可作为 execute() 的实现组件
    """

    plugin_id: str = "language.base"
    plugin_version: str = "1.0.0"

    @abstractmethod
    def reason_continuous(
        self,
        prompt: str,
        consciousness_state: Optional[np.ndarray] = None,
        max_steps: int = 50,
        convergence_threshold: float = 0.01,
    ) -> ContinuousReasoningResult:
        """连续状态推理 — 输出状态轨迹而非离散 token"""

    @abstractmethod
    def encode_to_state(self, text: str) -> np.ndarray:
        """文本 → 连续状态向量（跳过 tokenize 步骤）"""

    @abstractmethod
    def get_state_dim(self) -> int:
        """连续状态维度"""

    def generate(self, prompt: str, max_length: int = 100) -> str:
        """可选: 离散文本生成（向后兼容）"""
        return ""

    def encode(self, text: str) -> Any:
        """可选: 编码文本"""
        return self.encode_to_state(text)

    def health_check(self) -> bool:
        """检查插件可用性"""
        return True


class SequenceReasoningEngine(BaseModule):
    r"""(P37 审计：项目共约100个Engine类。SequenceReasoningEngine是序列推理引擎(L5)，包装ITransformerModel为ILanguagePlugin的适配器模式实现。)

    序列推理引擎 — 将任何 ITransformerModel 包装为 ILanguagePlugin

    内部机制:
      1. 用 encode() 产生初始状态向量
      2. 迭代推进状态: state(t+1) = f(state(t), consciousness_bias)
      3. 达到收敛或 max_steps 时输出 ContinuousReasoningResult
      4. 可选的 text_output 通过 decode(state) 生成自然语言

    这模拟了 CTM 的"连续思维机器"理念:
      不显式产生 token → 在连续状态空间中迭代推理 → 收敛到稳定态
    """

    def __init__(self, transformer_model: Any, state_dim: int = 512,
                 ema_decay: float = 0.85, device: str = "cpu"):
        self._model = transformer_model
        self._dim = state_dim
        self._ema_decay = ema_decay
        self._device = device
        self._initialized = False

    # ── ILanguagePlugin 兼容方法 ──

    def reason_continuous(
        self,
        prompt: str,
        consciousness_state: Optional[np.ndarray] = None,
        max_steps: int = 50,
        convergence_threshold: float = 0.01,
    ) -> ContinuousReasoningResult:
        t0 = time.time()
        try:
            state = self.encode_to_state(prompt)
        except Exception:
            state = np.zeros(self._dim, dtype=np.float64)
            state[0] = 1.0

        trajectory: List[np.ndarray] = [state.copy()]
        energy = 1.0

        for step in range(max_steps):
            prev = state.copy()
            diff = self._advance_state(state, consciousness_state)
            state = self._ema_decay * state + (1.0 - self._ema_decay) * diff
            nrm = float(np.linalg.norm(state))
            if nrm > 1e-12:
                state = state / nrm
            trajectory.append(state.copy())

            delta = float(np.linalg.norm(state - prev))
            if delta < convergence_threshold and step > 2:
                energy = delta
                break
            energy = delta

        elapsed = time.time() - t0

        # 尝试生成文本解释（如果模型支持）
        text_output = ""
        try:
            if hasattr(self._model, "decode") and callable(self._model.decode):
                text_output = self._model.decode(state)
            elif hasattr(self._model, "generate"):
                text_output = self._model.generate(prompt, max_length=80)
        except Exception as e:
            logger.debug("reason_continuous 操作失败: %s", e)

        return ContinuousReasoningResult(
            state_trajectory=np.stack(trajectory),
            final_state=state,
            energy=round(energy, 6),
            convergence_steps=min(step + 1, max_steps),
            text_output=text_output,
            confidence=round(1.0 / (1.0 + energy), 4),
            metadata={"elapsed_s": round(elapsed, 3), "dim": self._dim},
        )

    def encode_to_state(self, text: str) -> np.ndarray:
        """文本 → 连续状态（使用模型 encoder + 认知投影）"""
        try:
            if hasattr(self._model, "encode") and callable(self._model.encode):
                emb = self._model.encode(text)
                if hasattr(emb, "detach"):
                    emb = emb.detach().cpu().numpy()
                flat = np.asarray(emb, dtype=np.float64).flatten()
                return self._pad_or_truncate(flat)
        except Exception as e:
            logger.debug("encode_to_state 操作失败: %s", e)

        # Fallback: 字符级散列投影
        state = np.zeros(self._dim, dtype=np.float64)
        for i, ch in enumerate(text):
            idx = (ord(ch) * 2654435761) % self._dim
            state[idx] += 1.0 / (len(text) + 1)
        s_sum = float(np.sum(state))
        if s_sum > 0:
            state = state / s_sum
        return state

    def get_state_dim(self) -> int:
        return self._dim

    def generate(self, prompt: str, max_length: int = 100) -> str:
        try:
            if hasattr(self._model, "generate"):
                return self._model.generate(prompt, max_length)
        except Exception as e:
            logger.debug("generate 操作失败: %s", e)
        result = self.reason_continuous(prompt, max_steps=10)
        return result.text_output or prompt

    # ── 内部方法 ──

    def _advance_state(
        self, state: np.ndarray, consciousness: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """单步状态推进: 混合自身旋转 + 认知偏置"""
        # 自身旋转: 循环移位 + 缩放模拟酉演化
        shift = max(1, self._dim // 16)
        rotated = np.roll(state, shift)
        advanced = rotated * 0.7 + state * 0.3

        # 认知偏置注入
        if consciousness is not None:
            bias = np.asarray(consciousness, dtype=np.float64).flatten()
            bias = bias[:self._dim] if bias.size >= self._dim else np.pad(
                bias, (0, self._dim - bias.size))
            advanced = advanced + 0.3 * bias / (float(np.linalg.norm(bias)) + 1e-12)

        return advanced

    def _pad_or_truncate(self, arr: np.ndarray) -> np.ndarray:
        if arr.size >= self._dim:
            return arr[:self._dim]
        padded = np.zeros(self._dim, dtype=np.float64)
        padded[:arr.size] = arr
        return padded


# ═══════════════════════════════════════════════════════
# 3. 便捷工厂
# ═══════════════════════════════════════════════════════


def create_engine_for_model(
    model: Any, state_dim: int = 512, device: str = "cpu"
) -> SequenceReasoningEngine:
    """为任意模型创建序列推理引擎"""
    return SequenceReasoningEngine(model, state_dim=state_dim, device=device)


def create_engine_for_complete_trainer(
    complete_trainer: Any, state_dim: int = 512
) -> SequenceReasoningEngine:
    """为 CompleteTrainer 创建推理引擎"""
    model = getattr(complete_trainer, "model", complete_trainer)
    return SequenceReasoningEngine(model, state_dim=state_dim)


__all__ = [
    "ILanguagePlugin",
    "ContinuousReasoningResult",
    "SequenceReasoningEngine",
    "create_engine_for_model",
    "create_engine_for_complete_trainer",
]
