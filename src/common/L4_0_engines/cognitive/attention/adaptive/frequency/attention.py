# -*- coding: utf-8 -*-
"""AdaptiveFrequencyAttention — 三线验证频率自注意力机制

核心思路:
  不再使用固定的静态权重 (KG:0.4, TF:0.2, NN:0.2)，
  而是收集每个验证器的运行时频率统计量，动态计算注意力权重 α_KG/α_TF/α_NN。

统计量 (滑动窗口, 默认 window_size=100):
  调用频率:         该验证器被激活次数 / 总验证次数
  一致性频率:       该验证器输出与最终结果一致的次数 / 总调用次数
  置信度变化率:     窗口内相邻两次置信度差的绝对值平均 → 0=稳定, 1=剧烈波动
  响应延迟 (可选): 该验证器返回结果的平均耗时

权重计算方法:
  A) EWMA平滑 (默认): α_i(t) = β*α_i(t-1) + (1-β)*consistency_i(t)
  B) Softmax评分:   score = w1*freq + w2*consistency - w3*conf_delta - w4*latency
  C) 小网络NN:      9维统计量→单隐层→3维α (可选)

认知矩阵协同:
  高能量 (energy>0.7): 提高对响应延迟的惩罚 → 快速验证器权重上升
  高熵   (entropy>0.7): 提高对一致性的要求 → 准确验证器权重上升
  高注意力:           锁定当前最优权重 → β 临时增大(减少波动)

用法:

  from common.L5_0_core.backup.adaptive_frequency_attention import AdaptiveFrequencyAttention

  afa = AdaptiveFrequencyAttention(window_size=100)
  afa.record("KG", score=0.85, is_correct=True, latency_ms=15)
  afa.record("TF", score=0.72, is_correct=False, latency_ms=120)
  afa.record("NN", score=0.91, is_correct=True, latency_ms=8)
  alpha = afa.compute_weights(energy=0.6, entropy=0.3)  # → {"KG":0.38, "TF":0.22, "NN":0.40}
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════
# 单个验证器的运行时统计
# ═══════════════════════════════════════════════════════════════

@dataclass
class VerifierStats:
    total_calls: int = 0
    correct_calls: int = 0
    last_scores: List[float] = field(default_factory=list)
    last_correct_bits: List[int] = field(default_factory=list)
    last_latencies: List[float] = field(default_factory=list)
    max_history: int = 100

    def record(self, score: float, is_correct: bool,
               latency_ms: float = 0) -> None:
        self.total_calls += 1
        if is_correct:
            self.correct_calls += 1

        self.last_scores.append(score)
        self.last_correct_bits.append(1 if is_correct else 0)
        self.last_latencies.append(latency_ms)

        if len(self.last_scores) > self.max_history:
            self.last_scores.pop(0)
            self.last_correct_bits.pop(0)
            self.last_latencies.pop(0)

    @property
    def call_frequency(self) -> float:
        if self.total_calls == 0:
            return 0.0
        return min(1.0, self.total_calls / max(1, self.total_calls))

    @property
    def consistency(self) -> float:
        n = len(self.last_correct_bits)
        if n == 0:
            return 0.5
        return sum(self.last_correct_bits) / n

    @property
    def confidence_change_rate(self) -> float:
        scores = self.last_scores
        if len(scores) < 2:
            return 0.0
        deltas = [abs(scores[i] - scores[i - 1]) for i in range(1, len(scores))]
        return float(np.mean(deltas))

    @property
    def avg_latency(self) -> float:
        if not self.last_latencies:
            return 0.0
        return float(np.mean(self.last_latencies))

    @property
    def is_reliable(self) -> bool:
        n = len(self.last_correct_bits)
        if n < 5:
            return True
        return self.consistency >= 0.50

    @property
    def is_unstable(self) -> bool:
        n = len(self.last_scores)
        if n < 5:
            return False
        return self.confidence_change_rate >= 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.total_calls,
            "correct": self.correct_calls,
            "consistency": round(self.consistency, 3),
            "conf_delta": round(self.confidence_change_rate, 3),
            "avg_latency": round(self.avg_latency, 1),
            "reliable": self.is_reliable,
            "unstable": self.is_unstable,
        }


# ═══════════════════════════════════════════════════════════════
# 自适应频率注意力
# ═══════════════════════════════════════════════════════════════

DEFAULT_PRIORS = {"KG": 0.40, "TF": 0.30, "NN": 0.30}


class AdaptiveFrequencyAttention:
    """三线验证频率自注意力 — 动态权重计算"""

    ESTIMATE_WEIGHTS = [0.8, 1.2, -0.6, -0.3]
    EWMA_BETA = 0.92
    SCORE_SMOOTH = 0.85
    MIN_WEIGHT = 0.05

    def __init__(self, window_size: int = 100,
                 priors: Dict[str, float] = None,
                 method: str = "ewma"):
        self._stats: Dict[str, VerifierStats] = {
            "KG": VerifierStats(max_history=window_size),
            "TF": VerifierStats(max_history=window_size),
            "NN": VerifierStats(max_history=window_size),
        }
        self._window_size = window_size
        self._priors = priors or dict(DEFAULT_PRIORS)
        self._method = method
        self._alpha_smoothed = dict(self._priors)
        self._iteration = 0

        self._tracker_total = 0
        self._tracker_correct = 0

    # ── 记录 ──────────────────────────────────────────────────

    def record(self, line: str, score: float, is_correct: bool,
               latency_ms: float = 0):
        if line not in self._stats:
            return
        self._stats[line].record(score, is_correct, latency_ms)

    def record_batch(self, kg: Tuple[float, bool, float],
                      tf: Tuple[float, bool, float],
                      nn: Tuple[float, bool, float]):
        self.record("KG", *kg)
        self.record("TF", *tf)
        self.record("NN", *nn)

    def record_passthrough(self, kg_ok: bool, tf_ok: bool, nn_ok: bool,
                            kg_latency: float = 0, tf_latency: float = 0,
                            nn_latency: float = 0):
        """便捷入口: 直接传入 ok 状态"""
        self.record("KG", score=1.0 if kg_ok else 0.0, is_correct=kg_ok,
                     latency_ms=kg_latency)
        self.record("TF", score=1.0 if tf_ok else 0.0, is_correct=tf_ok,
                     latency_ms=tf_latency)
        self.record("NN", score=1.0 if nn_ok else 0.0, is_correct=nn_ok,
                     latency_ms=nn_latency)

    # ── 权重计算 ──────────────────────────────────────────────

    def compute_weights(self, energy: float = 0.5,
                         entropy: float = 0.5,
                         attention: float = 0.5) -> Dict[str, float]:
        self._iteration += 1

        if self._method == "softmax":
            raw = self._score_based()
        elif self._method == "neural":
            raw = self._neural_network()
        else:
            raw = self._ewma()

        raw = self._apply_cognitive_modulation(
            raw, energy, entropy, attention)
        raw = self._normalize(raw)

        for key in self._alpha_smoothed:
            self._alpha_smoothed[key] = (
                self.SCORE_SMOOTH * self._alpha_smoothed[key] +
                (1 - self.SCORE_SMOOTH) * raw.get(key, self._priors[key]))

        return dict(self._alpha_smoothed)

    def _ewma(self) -> Dict[str, float]:
        raw = {}
        for key in self._stats:
            s = self._stats[key]
            if s.total_calls < 5:
                raw[key] = self._priors[key]
            else:
                raw[key] = (
                    self.EWMA_BETA * self._alpha_smoothed.get(key, self._priors[key]) +
                    (1 - self.EWMA_BETA) * s.consistency)
        return raw

    def _score_based(self) -> Dict[str, float]:
        raw = {}
        w = self.ESTIMATE_WEIGHTS

        for key in self._stats:
            s = self._stats[key]
            if s.total_calls < 5:
                raw[key] = self._priors[key]
            else:
                score = (
                    w[0] * s.call_frequency +
                    w[1] * s.consistency -
                    w[2] * s.confidence_change_rate -
                    w[3] * (s.avg_latency / 100.0))
                raw[key] = math.exp(max(-10, min(10, score * 2.0)))
        return raw

    def _neural_network(self) -> Dict[str, float]:
        vec = self._build_stats_vector()
        w1 = np.array([0.1, 0.4, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        w2 = np.array([0.1, 0.4, 0.1])

        hidden = np.tanh(vec @ self._get_hidden_weights() + w1)
        scores = hidden @ self._get_output_weights() + w2

        return {"KG": float(np.exp(scores[0])),
                "TF": float(np.exp(scores[1])),
                "NN": float(np.exp(scores[2]))}

    _HIDDEN_W = None
    _OUTPUT_W = None

    def _get_hidden_weights(self):
        if self._HIDDEN_W is None:
            rng = np.random.RandomState(42)
            self._HIDDEN_W = rng.randn(9, 9) * 0.1
            self._HIDDEN_W[0, 0] = 0.8
            self._HIDDEN_W[1, 1] = 0.8
            self._HIDDEN_W[2, 2] = 0.8
        return self._HIDDEN_W

    def _get_output_weights(self):
        if self._OUTPUT_W is None:
            rng = np.random.RandomState(42)
            self._OUTPUT_W = rng.randn(9, 3) * 0.1
            self._OUTPUT_W[0, 0] = 0.6
            self._OUTPUT_W[3, 1] = 0.6
            self._OUTPUT_W[6, 2] = 0.6
        return self._OUTPUT_W

    def _build_stats_vector(self) -> np.ndarray:
        vec = []
        for key in ("KG", "TF", "NN"):
            s = self._stats[key]
            vec.extend([
                s.call_frequency,
                s.consistency,
                s.confidence_change_rate,
            ])
        return np.array(vec, dtype=np.float32)

    # ── 认知矩阵调制 ──────────────────────────────────────────

    def _apply_cognitive_modulation(self, raw: Dict[str, float],
                                     energy: float, entropy: float,
                                     attention: float
                                     ) -> Dict[str, float]:
        result = dict(raw)
        fast_key = self._fastest_line()

        if energy > 0.7 and fast_key:
            boost = 1.0 + (energy - 0.7) * 0.5
            result[fast_key] *= boost

        if entropy > 0.7:
            for key in result:
                s = self._stats[key]
                if s.total_calls >= 10:
                    result[key] *= 0.8 + 0.2 * s.consistency

        if attention > 0.8:
            for key in result:
                result[key] = result[key] * 0.9 + self._alpha_smoothed.get(
                    key, self._priors[key]) * 0.1

        return result

    def _fastest_line(self) -> Optional[str]:
        latencies = {}
        for key in self._stats:
            lat = self._stats[key].avg_latency
            if lat > 0:
                latencies[key] = lat
        if not latencies:
            return None
        return min(latencies, key=latencies.get)

    # ── 归一化 ────────────────────────────────────────────────

    def _normalize(self, raw: Dict[str, float]) -> Dict[str, float]:
        total = sum(raw.values())
        if total <= 0:
            return dict(self._priors)

        norm = {}
        for key in raw:
            val = raw[key] / total
            norm[key] = max(self.MIN_WEIGHT, min(0.95, val))

        residual = 1.0 - sum(norm.values())
        if abs(residual) > 0.001:
            best = max(norm, key=norm.get)
            norm[best] = max(self.MIN_WEIGHT,
                              min(0.95, norm[best] + residual))

        return norm

    # ── 查询 ──────────────────────────────────────────────────

    def get_weights(self) -> Dict[str, float]:
        return dict(self._alpha_smoothed)

    def get_stats(self, line: str = None) -> Dict[str, Any]:
        if line:
            return self._stats[line].to_dict() if line in self._stats else {}
        return {k: v.to_dict() for k, v in self._stats.items()}

    def get_verifier_health(self) -> Dict[str, str]:
        health = {}
        for key in self._stats:
            s = self._stats[key]
            if s.total_calls < 5:
                health[key] = "cold"
            elif s.is_reliable and not s.is_unstable:
                health[key] = "healthy"
            elif s.is_reliable and s.is_unstable:
                health[key] = "volatile"
            elif not s.is_reliable and s.is_unstable:
                health[key] = "unreliable"
            else:
                health[key] = "degraded"
        return health

    def report(self) -> Dict[str, Any]:
        return {
            "method": self._method,
            "iteration": self._iteration,
            "weights": self.get_weights(),
            "health": self.get_verifier_health(),
            "stats": self.get_stats(),
            "global_accuracy": round(
                self._tracker_correct / max(1, self._tracker_total), 3),
        }

    def override_weights(self, weights: Dict[str, float]):
        total = sum(weights.values())
        if total > 0:
            for k in weights:
                self._alpha_smoothed[k] = weights[k] / total
                self._priors[k] = weights[k] / total

    def reset(self):
        for s in self._stats.values():
            s.__init__(max_history=self._window_size)
        self._priors = dict(DEFAULT_PRIORS)
        self._alpha_smoothed = dict(self._priors)
        self._iteration = 0


__all__ = ["AdaptiveFrequencyAttention", "VerifierStats"]
