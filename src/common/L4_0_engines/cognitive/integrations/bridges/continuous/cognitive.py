# -*- coding: utf-8 -*-
r"""
连续认知桥接 — 去除离散化步骤，直接消费连续状态

四项建议对齐:
  2. 强化认知矩阵的连续状态特性，去除离散化步骤
  4. CTM 连续思维 → 认知矩阵，不经过 token→embed→decode

设计:
  - 将 LanguagePlugin.reason_continuous() 输出的 state_trajectory
    直接注入 CognitiveConsciousnessMatrix.update()
  - 去掉中间的 tokenize → embedding → decode 离散化步骤
  - 认知矩阵的 4 维张量更新公式使用连续状态残差连接

数据流:
  ILanguagePlugin.reason_continuous(prompt)
    → ContinuousReasoningResult(state_trajectory, final_state)
      → ContinuousCognitiveBridge.inject()
        → CognitiveConsciousnessMatrix.update(sensory=state)
          → 4D matrix FFT → energy → knowledge integration
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ._types import ContinuousInjectionResult

logger = logging.getLogger("ContinuousCognitiveBridge")


class ContinuousCognitiveBridge(BaseModule):
    r"""
    连续认知桥 — 语言模型连续状态 → 认知意识矩阵

    去除的离散化步骤:
      ❌ tokenize(text) → [token_ids]
      ❌ embed(token_ids) → [batch, seq, d_model]
      ❌ transformer_forward(embeddings) → logits
      ❌ decode(logits) → tokens
      ❌ entity_extract(tokens) → concepts
      ✅ reason_continuous(text) → state_trajectory → matrix.inject()

    认知对齐公式:
      matrix(t+1) = matrix(t) + α × project(state(t))
      energy = FFT(matrix(t+1))
      resonance = cos_sim(energy_spectrum, state_spectrum)
    """

    def __init__(self, state_dim: int = 512,
                 injection_alpha: float = 0.3,
                 time_steps: int = 50):
        self._state_dim = state_dim
        self._alpha = injection_alpha
        self._time_steps = time_steps
        self._cognitive_matrix: Any = None
        self._language_engine: Any = None
        self._history: List[ContinuousInjectionResult] = []
        self._cumulative_state: Optional[np.ndarray] = None

    # ── 绑定 ──

    def bind_cognitive_matrix(self, matrix: Any) -> None:
        self._cognitive_matrix = matrix
        logger.info("[ContinuousBridge] 已绑定 CognitiveConsciousnessMatrix")

    def bind_language_engine(self, engine: Any) -> None:
        self._language_engine = engine
        logger.info("[ContinuousBridge] 已绑定 LanguagePlugin")

    # ── 核心注入 ──

    def inject_from_text(
        self,
        text: str,
        consciousness_state: Optional[np.ndarray] = None,
        max_steps: int = 50,
    ) -> ContinuousInjectionResult:
        if self._language_engine is None:
            return ContinuousInjectionResult(metadata={"error": "no language engine"})

        state_traj = None
        final_state = None

        # 尝试 reason_continuous
        if hasattr(self._language_engine, "reason_continuous"):
            result = self._language_engine.reason_continuous(
                text, consciousness_state, max_steps=max_steps)
            state_traj = result.state_trajectory
            final_state = result.final_state
            energy_input = result.energy
        elif hasattr(self._language_engine, "encode_to_state"):
            final_state = self._language_engine.encode_to_state(text)
            energy_input = 1.0
        else:
            final_state = self._text_to_state_fallback(text)
            energy_input = 0.5

        return self._inject_state(final_state, energy_input,
                                  source="text")

    def inject_state(
        self, state: np.ndarray, energy: float = 1.0
    ) -> ContinuousInjectionResult:
        return self._inject_state(state, energy, source="direct")

    def _inject_state(
        self, state: np.ndarray, energy: float, source: str
    ) -> ContinuousInjectionResult:
        flat = np.asarray(state, dtype=np.float64).flatten()
        flat = self._pad_or_truncate(flat, self._state_dim)

        # EMA 累积（模拟 CTM 的持续收敛）
        if self._cumulative_state is None:
            self._cumulative_state = flat.copy()
        else:
            self._cumulative_state = (
                0.7 * self._cumulative_state + 0.3 * flat
            )

        nrm = float(np.linalg.norm(self._cumulative_state))
        normalized = (
            self._cumulative_state / nrm if nrm > 1e-12
            else self._cumulative_state
        )

        result = ContinuousInjectionResult(
            source=source,
            state_norm=round(nrm, 4),
            energy_delta=round(energy, 6),
        )

        # 注入认知矩阵
        if self._cognitive_matrix is not None:
            try:
                before_coherence = getattr(
                    self._cognitive_matrix, "coherence", lambda: 0.0)()

                # 对齐维度
                sensory = self._align_to_matrix(normalized)

                self._cognitive_matrix.update(
                    sensory_input=sensory,
                    residual=True,
                    residual_weight=self._alpha,
                )

                after_coherence = getattr(
                    self._cognitive_matrix, "coherence", lambda: 0.0)()
                result.coherence_after = round(after_coherence, 4)

                # 共振检查
                try:
                    result.resonance_strength = round(
                        self._cognitive_matrix.resonate_with(
                            self._get_frequency_spectrum(normalized)
                        ), 4)
                except Exception as e:
                    logger.warning("_inject_state 执行失败: %s", e)
            except Exception as exc:
                result.metadata["inject_error"] = str(exc)[:80]

        self._history.append(result)
        if len(self._history) > 200:
            self._history = self._history[-200:]

        return result

    def _align_to_matrix(self, state: np.ndarray) -> np.ndarray:
        if self._cognitive_matrix is None:
            return state
        try:
            target_dim = getattr(self._cognitive_matrix, "entity_dim", 64)
            target_dim *= getattr(self._cognitive_matrix, "state_dim", 8)
            target_dim = min(target_dim, 512)
        except Exception as e:
            logger.warning("_align_to_matrix 执行失败: %s", e)
            target_dim = self._state_dim
        return self._pad_or_truncate(state, target_dim)

    # ── 统计 ──

    def get_stats(self) -> Dict[str, Any]:
        coherence_vals = [r.coherence_after for r in self._history
                          if r.coherence_after > 0]
        return {
            "total_injections": len(self._history),
            "avg_coherence": round(float(np.mean(coherence_vals)), 4)
            if coherence_vals else 0.0,
            "avg_resonance": round(float(np.mean(
                [r.resonance_strength for r in self._history])), 4),
            "cumulative_norm": round(float(np.linalg.norm(
                self._cumulative_state)), 4)
            if self._cumulative_state is not None else 0.0,
            "recent_energy": [r.energy_delta for r in self._history[-10:]],
        }

    def get_cumulative_state(self) -> Optional[np.ndarray]:
        return (self._cumulative_state.copy()
                if self._cumulative_state is not None else None)

    # ── 工具 ──

    @staticmethod
    def _pad_or_truncate(arr: np.ndarray, dim: int) -> np.ndarray:
        if arr.size >= dim:
            return arr[:dim]
        padded = np.zeros(dim, dtype=np.float64)
        padded[:arr.size] = arr
        return padded

    @staticmethod
    def _text_to_state_fallback(text: str) -> np.ndarray:
        state = np.zeros(512, dtype=np.float64)
        for i, ch in enumerate(text):
            idx = (ord(ch) * 2654435761) % 512
            state[idx] += 1.0 / (len(text) + 1)
        s_sum = float(np.sum(state))
        if s_sum > 0:
            state = state / s_sum
        return state

    @staticmethod
    def _get_frequency_spectrum(signal: np.ndarray) -> np.ndarray:
        fft = np.fft.rfft(signal)
        magnitude = np.abs(fft)
        nrm = float(np.linalg.norm(magnitude))
        if nrm > 1e-12:
            magnitude = magnitude / nrm
        return magnitude


# ═══════════════════════════════════════════════════════
# 4. 便捷入口
# ═══════════════════════════════════════════════════════


def create_continuous_bridge(
    cognitive_matrix: Any = None,
    language_engine: Any = None,
    state_dim: int = 512,
) -> ContinuousCognitiveBridge:
    bridge = ContinuousCognitiveBridge(state_dim=state_dim)
    if cognitive_matrix is not None:
        bridge.bind_cognitive_matrix(cognitive_matrix)
    if language_engine is not None:
        bridge.bind_language_engine(language_engine)
    return bridge


__all__ = [
    "ContinuousCognitiveBridge",
    "ContinuousInjectionResult",
    "create_continuous_bridge",
]
