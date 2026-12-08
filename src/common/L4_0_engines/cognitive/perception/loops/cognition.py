"""
感知→认知→Token 全链路闭环编排器

补齐天道系统运行时的五大阶段闭环:
  感知(视觉/文本) → 认知矩阵波值更新 → 知识图谱概念激活
  → Transformer条件编码 → Token ID生成 → Token嵌入回流矩阵(自指更新)

解决四个关键缺口:
  P0: Token嵌入→矩阵回流 (闭环最致命断裂:"我说话后无法感知自己说了什么")
  P1: 全链路统一编排器 (五个局部编排器各自运行, 无串联)
  P2: 矩阵→知识图谱反向桥 (矩阵状态变化回写KG概念权重)
  P3: 深层认知交叉注意力 (当前仅 logits+=bias*0.5, 缺cross-attention K/V注入)

核心组件:
  TokenEmbeddingFeedback    — 将生成的token序列嵌入后回流注入认知矩阵 (P0)
  KGMatrixBackBridge        — 认知矩阵波值变化反向更新知识图谱概念权重 (P2)
  CognitiveCrossAttention   — 认知状态作为Transformer cross-attention的K/V (P3)
  PerceptionCognitionLoop   — 全链路五阶段统一tick循环 (P1)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
_logger = logging.getLogger(__name__)
try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("cognition 执行失败: %s", e)
    _HAS_TORCH = False
    import types
    torch = None
    nn = types.SimpleNamespace(Module=object, Parameter=object, ParameterDict=dict)
from common.L1_0_definitions.constants.path_constants import config_get
from common.L1_0_definitions.types.cognitive.perception_cognition_loop_types import (
    LoopPhase,
    LoopStep,
)

logger = logging.getLogger(__name__)


@dataclass
class CognitiveSignal:
    energy: float = 0.5
    entropy: float = 0.3
    attention: float = 0.5
    frequency_peak: float = 10.0
    coherence: float = 0.7
    amplitude: float = 0.5
    phase: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "energy": round(self.energy, 4),
            "entropy": round(self.entropy, 4),
            "attention": round(self.attention, 4),
            "frequency_peak": round(self.frequency_peak, 2),
            "coherence": round(self.coherence, 4),
            "amplitude": round(self.amplitude, 4),
        }

    def to_ndarray(self, dim: int = 8) -> np.ndarray:
        base = np.array([self.energy, self.entropy, self.attention,
                         self.frequency_peak / 100.0, self.coherence,
                         self.amplitude, self.phase, 0.0], dtype=np.float32)
        if dim > 8:
            return np.pad(base, (0, dim - 8), mode='constant')
        return base[:dim]


class TokenEmbeddingFeedback(BaseModule):
    """P0: Token嵌入→认知矩阵回流 — 闭合自指循环"""

    def __init__(self, embed_dim: int = 64, feedback_strength: float = 0.1):
        self.embed_dim = embed_dim
        self.feedback_strength = feedback_strength
        self._embed_cache: Dict[str, np.ndarray] = {}
        self._feedback_history: List[Dict[str, Any]] = []
        self._max_history: int = 100

    def build_feedback_vector(
        self, token_ids: List[int], vocab_embed_fn: Optional[Callable] = None
    ) -> np.ndarray:
        feedback = np.zeros(self.embed_dim, dtype=np.float32)
        weight_sum = 0.0

        for i, tid in enumerate(token_ids):
            if vocab_embed_fn is not None:
                try:
                    emb = np.array(vocab_embed_fn(tid), dtype=np.float32).flatten()
                except Exception as e:
                    logger.debug("build_feedback_vector 执行失败: %s", e)
                    emb = self._fallback_embed(tid)
            else:
                emb = self._fallback_embed(tid)

            w = 1.0 / (1.0 + i * 0.3)
            feedback[:min(len(emb), self.embed_dim)] += (
                emb[:self.embed_dim] * w)
            weight_sum += w

        if weight_sum > 0:
            feedback /= weight_sum

        feedback = feedback * self.feedback_strength
        return feedback

    def _fallback_embed(self, token_id: int) -> np.ndarray:
        key = str(token_id)
        if key not in self._embed_cache:
            seed = int(hashlib.md5(key.encode()).hexdigest(), 16) % (2**31)
            rng = np.random.RandomState(seed)
            self._embed_cache[key] = (
                rng.randn(self.embed_dim).astype(np.float32) * 0.05)
        return self._embed_cache[key]

    def inject_into_matrix(
        self, matrix: np.ndarray, feedback_vector: np.ndarray
    ) -> np.ndarray:
        if matrix.ndim == 2:
            rows = min(matrix.shape[0], len(feedback_vector))
            matrix[:rows] += feedback_vector[:rows, np.newaxis] * self.feedback_strength
        elif matrix.ndim == 1:
            elems = min(len(matrix), len(feedback_vector))
            matrix[:elems] += feedback_vector[:elems] * self.feedback_strength
        return matrix

    def record_feedback(self, tick: int, token_ids: List[int],
                        signal_before: CognitiveSignal,
                        signal_after: CognitiveSignal) -> None:
        self._feedback_history.append({
            "tick": tick,
            "token_count": len(token_ids),
            "energy_delta": round(signal_after.energy - signal_before.energy, 4),
            "entropy_delta": round(signal_after.entropy - signal_before.entropy, 4),
        })
        if len(self._feedback_history) > self._max_history:
            self._feedback_history = self._feedback_history[-self._max_history:]

    def get_history(self) -> List[Dict[str, Any]]:
        return self._feedback_history


class KGMatrixBackBridge(BaseModule):
    """P2: 认知矩阵波值变化→反向更新知识图谱概念权重"""

    def __init__(self, bridge_strength: float = 0.05):
        self.bridge_strength = bridge_strength
        self._concept_activations: Dict[str, float] = {}
        self._pushed_count: int = 0

    def compute_concept_activations(
        self, signal: CognitiveSignal, matrix: np.ndarray
    ) -> Dict[str, float]:
        activations: Dict[str, float] = {}

        if signal.energy > 0.6:
            activations["能量"] = signal.energy - 0.5
        if signal.entropy > 0.4:
            activations["混沌"] = signal.entropy - 0.3
        if signal.attention > 0.6:
            activations["聚焦"] = signal.attention - 0.5
        if signal.coherence > 0.75:
            activations["有序"] = signal.coherence - 0.6
        if signal.coherence < 0.3:
            activations["无序"] = 0.4 - signal.coherence

        matrix_flat = matrix.flatten()
        if len(matrix_flat) > 0:
            m_mean = float(np.mean(np.abs(matrix_flat)))
            m_std = float(np.std(matrix_flat))
            if m_mean > 0.5:
                activations["活跃"] = min(1.0, m_mean * 0.8)
            if m_std > 2.0:
                activations["波动"] = min(1.0, m_std * 0.3)

        for concept, activation in activations.items():
            if concept not in self._concept_activations:
                self._concept_activations[concept] = 0.0
            self._concept_activations[concept] = (
                self._concept_activations[concept] * (1 - self.bridge_strength)
                + activation * self.bridge_strength
            )
        return activations

    def push_to_knowledge_graph(
        self,
        kg_update_fn: Optional[Callable[[str, float], None]] = None,
    ) -> int:
        pushed = 0
        for concept, weight in self._concept_activations.items():
            if weight > 0.1 and kg_update_fn is not None:
                try:
                    kg_update_fn(concept, weight)
                    pushed += 1
                except Exception as e:
                    logger.warning("push_to_knowledge_graph 执行失败: %s", e)
        self._pushed_count += pushed
        return pushed

    def get_activated_concepts(self, threshold: float = 0.1) -> Dict[str, float]:
        return {k: v for k, v in self._concept_activations.items() if v > threshold}

    def get_bridge_stats(self) -> Dict[str, Any]:
        return {
            "tracked_concepts": len(self._concept_activations),
            "active_concepts": len(self.get_activated_concepts()),
            "total_pushed": self._pushed_count,
        }


class CognitiveCrossAttention(nn.Module, BaseModule):
    """P3: 认知状态作为Transformer decoder cross-attention的Key/Value

    [P444] 交叉注意力为 numpy 占位实现（K/V 不可微），未接入 unified_training；属自述 P3 缺口
    [P444-torch化 2026-10-01] 权重 _W_k/_W_v 已注册 nn.Parameter，可微可训练；
        compute_kv 走 autograd（返回 Tensor），apply_cross_attention/adjust_attention_by_cognitive
        双分支（torch 张量输入走 autograd，numpy 输入走原 numpy 兼容路径）；未接入 unified_training
    """

    def __init__(self, cognitive_dim: int = 8, kv_dim: int = 64):
        nn.Module.__init__(self)
        self.cognitive_dim = cognitive_dim
        self.kv_dim = kv_dim
        if _HAS_TORCH:
            # 保持与原 numpy 同分布：randn * 0.02
            self._W_k = nn.Parameter(torch.randn(cognitive_dim, kv_dim) * 0.02)
            self._W_v = nn.Parameter(torch.randn(cognitive_dim, kv_dim) * 0.02)
        else:
            # L8 降级：无 torch 环境时回退为 numpy 权重
            self._W_k = np.random.randn(cognitive_dim, kv_dim).astype(np.float32) * 0.02
            self._W_v = np.random.randn(cognitive_dim, kv_dim).astype(np.float32) * 0.02

    def compute_kv(
        self, signal: CognitiveSignal
    ) -> Tuple[np.ndarray, np.ndarray]:
        c = signal.to_ndarray(self.cognitive_dim)
        if _HAS_TORCH:
            c_t = torch.as_tensor(c, dtype=torch.float32)
            k = c_t @ self._W_k
            v = c_t @ self._W_v
            return k, v
        k = c @ self._W_k
        v = c @ self._W_v
        return k, v

    def apply_cross_attention(
        self, query: np.ndarray, k: np.ndarray, v: np.ndarray,
        temperature: float = 1.0,
    ) -> np.ndarray:
        if _HAS_TORCH and any(isinstance(x, torch.Tensor) for x in (query, k, v)):
            return self._apply_cross_attention_torch(query, k, v, temperature)
        q = query.reshape(-1)
        if q.shape[0] > k.shape[0]:
            q = q[:k.shape[0]]
        elif q.shape[0] < k.shape[0]:
            q = np.pad(q, (0, k.shape[0] - q.shape[0]))
        scores = np.dot(q, k) / max(temperature, 0.01)
        if np.abs(scores) > 50:
            scores = np.clip(scores, -50, 50)
        attention_weights = np.exp(scores) / (np.exp(scores).sum() + 1e-8)
        cognitive_context = attention_weights * v
        return cognitive_context / (np.linalg.norm(cognitive_context) + 1e-8)

    def _apply_cross_attention_torch(
        self, query: "torch.Tensor", k: "torch.Tensor", v: "torch.Tensor",
        temperature: float = 1.0,
    ) -> "torch.Tensor":
        # 与 numpy 路径逐行等价的 autograd 版本
        q = query.reshape(-1)
        if q.shape[0] > k.shape[0]:
            q = q[:k.shape[0]]
        elif q.shape[0] < k.shape[0]:
            q = torch.nn.functional.pad(q, (0, k.shape[0] - q.shape[0]))
        scores = (q @ k) / max(temperature, 0.01)
        scores = torch.clamp(scores, -50, 50)
        attention_weights = torch.exp(scores) / (torch.exp(scores).sum() + 1e-8)
        cognitive_context = attention_weights * v
        return cognitive_context / (torch.linalg.norm(cognitive_context) + 1e-8)

    def adjust_attention_by_cognitive(
        self, attention_weights: np.ndarray, signal: CognitiveSignal
    ) -> np.ndarray:
        if _HAS_TORCH and isinstance(attention_weights, torch.Tensor):
            return self._adjust_attention_by_cognitive_torch(attention_weights, signal)
        focus_factor = signal.attention * 0.5 + 0.5
        entropy_spread = signal.entropy * 0.3
        adjusted = attention_weights * focus_factor + entropy_spread
        adjusted = np.abs(adjusted)
        s = adjusted.sum()
        if s > 0:
            adjusted /= s
        return adjusted

    def _adjust_attention_by_cognitive_torch(
        self, attention_weights: "torch.Tensor", signal: CognitiveSignal
    ) -> "torch.Tensor":
        focus_factor = signal.attention * 0.5 + 0.5
        entropy_spread = signal.entropy * 0.3
        adjusted = attention_weights * focus_factor + entropy_spread
        adjusted = torch.abs(adjusted)
        s = adjusted.sum()
        if s > 0:
            adjusted = adjusted / s
        return adjusted


class PerceptionCognitionLoop(BaseModule):
    """全链路五阶段统一tick循环编排器"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._tick: int = 0
        self._phase: LoopPhase = LoopPhase.PERCEPTION
        self._status: str = "idle"

        self.feedback = TokenEmbeddingFeedback(
            embed_dim=self.config.get("embed_dim", 64),
            feedback_strength=self.config.get("feedback_strength", 0.1))
        self.kg_bridge = KGMatrixBackBridge(
            bridge_strength=self.config.get("kg_bridge_strength", 0.05))
        self.cross_attn = CognitiveCrossAttention(
            cognitive_dim=self.config.get("cognitive_dim", 8),
            kv_dim=self.config.get("kv_dim", 64))

        self._cognitive_signal = CognitiveSignal()
        self._matrix: np.ndarray = np.zeros((64, 32), dtype=np.float32)
        self._latest_tokens: List[int] = []
        self._loop_history: List[LoopStep] = []
        self._max_loop_history: int = 500

        self._perception_fn: Optional[Callable] = None
        self._matrix_update_fn: Optional[Callable] = None
        self._kg_query_fn: Optional[Callable] = None
        self._kg_update_fn: Optional[Callable] = None
        self._transformer_encode_fn: Optional[Callable] = None
        self._token_decode_fn: Optional[Callable] = None
        self._vocab_embed_fn: Optional[Callable] = None

        self._signal_extract_fn: Optional[Callable] = None

        self.total_loops: int = 0
        self._cumulative_latency: float = 0.0

        logger.info("感知认知Token闭环编排器初始化完成")

    def bind_perception(self, fn: Callable) -> None:
        self._perception_fn = fn

    def bind_matrix_update(self, fn: Callable) -> None:
        self._matrix_update_fn = fn

    def bind_kg_query(self, fn: Callable) -> None:
        self._kg_query_fn = fn

    def bind_kg_update(self, fn: Callable) -> None:
        self._kg_update_fn = fn

    def bind_transformer_encode(self, fn: Callable) -> None:
        self._transformer_encode_fn = fn

    def bind_token_decode(self, fn: Callable) -> None:
        self._token_decode_fn = fn

    def bind_vocab_embed(self, fn: Callable) -> None:
        self._vocab_embed_fn = fn

    def bind_signal_extractor(self, fn: Callable) -> None:
        self._signal_extract_fn = fn

    def tick(self, n: int = 1) -> int:
        for _ in range(n):
            self._tick += 1
            self._step()
        return self._tick

    def _step(self) -> LoopStep:
        t0 = time.time()
        steps: List[LoopStep] = []

        # ── 阶段1: 感知 ──
        step1 = self._phase_perception()
        steps.append(step1)

        # ── 阶段2: 认知矩阵更新 ──
        step2 = self._phase_cognitive_matrix()
        steps.append(step2)

        # ── 阶段3: 知识图谱概念激活 + 反向桥 ──
        step3 = self._phase_knowledge_graph()
        steps.append(step3)

        # ── 阶段4: Transformer条件编码 + Token解码 ──
        step4 = self._phase_transformer()
        steps.append(step4)

        # ── 阶段5: Token嵌入回流矩阵 (P0闭合) ──
        step5 = self._phase_token_feedback()
        steps.append(step5)

        latency = (time.time() - t0) * 1000
        self._cumulative_latency += latency
        self.total_loops += 1

        final_step = LoopStep(
            phase=LoopPhase.TOKEN_FEEDBACK, tick=self._tick,
            timestamp=time.time(), latency_ms=latency,
            metadata={"sub_steps": len(steps)})
        self._loop_history.append(final_step)
        if len(self._loop_history) > self._max_loop_history:
            self._loop_history = self._loop_history[-self._max_loop_history:]
        return final_step

    def _phase_perception(self) -> LoopStep:
        step = LoopStep(phase=LoopPhase.PERCEPTION,
                        tick=self._tick, timestamp=time.time())
        if self._perception_fn is not None:
            try:
                result = self._perception_fn()
                if isinstance(result, np.ndarray):
                    step.output_shape = result.shape
            except Exception as e:
                logger.warning("感知阶段异常: %s", e)
        return step

    def _phase_cognitive_matrix(self) -> LoopStep:
        step = LoopStep(phase=LoopPhase.COGNITIVE_MATRIX,
                        tick=self._tick, timestamp=time.time())
        try:
            if self._matrix_update_fn is not None:
                self._matrix = self._matrix_update_fn(self._matrix)
                step.output_shape = self._matrix.shape
            else:
                noise = np.random.randn(*self._matrix.shape).astype(np.float32) * 0.01
                self._matrix = self._matrix * 0.95 + noise
                step.output_shape = self._matrix.shape

            if self._signal_extract_fn is not None:
                sig = self._signal_extract_fn(self._matrix)
                if isinstance(sig, (dict, CognitiveSignal)):
                    if isinstance(sig, dict):
                        self._cognitive_signal = CognitiveSignal(**{
                            k: float(sig.get(k, getattr(self._cognitive_signal, k, 0.5)))
                            for k in ["energy", "entropy", "attention",
                                      "frequency_peak", "coherence", "amplitude", "phase"]
                        })
                    else:
                        self._cognitive_signal = sig
            else:
                self._cognitive_signal.energy = float(
                    0.5 + 0.3 * np.tanh(np.mean(self._matrix) * 3))
                self._cognitive_signal.entropy = float(
                    0.3 + 0.2 * np.std(self._matrix) / max(np.std(self._matrix) + 1, 0.1))
                self._cognitive_signal.attention = float(
                    np.clip(0.5 + np.max(np.abs(self._matrix)) * 0.3, 0, 1))
        except Exception as e:
            logger.warning("认知矩阵阶段异常: %s", e)
        return step

    def _phase_knowledge_graph(self) -> LoopStep:
        step = LoopStep(phase=LoopPhase.KNOWLEDGE_GRAPH,
                        tick=self._tick, timestamp=time.time())
        try:
            if self._kg_query_fn is not None:
                self._kg_query_fn(self._cognitive_signal.to_dict())

            activations = self.kg_bridge.compute_concept_activations(
                self._cognitive_signal, self._matrix)
            step.metadata["activated_concepts"] = list(activations.keys())

            self.kg_bridge.push_to_knowledge_graph(self._kg_update_fn)
        except Exception as e:
            logger.warning("知识图谱阶段异常: %s", e)
        return step

    def _phase_transformer(self) -> LoopStep:
        step = LoopStep(phase=LoopPhase.TRANSFORMER,
                        tick=self._tick, timestamp=time.time())
        try:
            k, v = self.cross_attn.compute_kv(self._cognitive_signal)
            step.metadata["cross_attn_kv"] = (k.shape, v.shape)

            if self._transformer_encode_fn is not None:
                transformer_output = self._transformer_encode_fn(
                    self._cognitive_signal.to_dict(), self._matrix)
                step.metadata["has_transformer_output"] = True
            else:
                transformer_output = None
                step.metadata["has_transformer_output"] = False

            if self._token_decode_fn is not None and transformer_output is not None:
                tokens = self._token_decode_fn(
                    transformer_output, self._cognitive_signal.to_dict())
                if isinstance(tokens, (list, tuple)):
                    self._latest_tokens = list(tokens)
                    step.metadata["token_count"] = len(self._latest_tokens)
            else:
                step.metadata["token_count"] = 0
                step.metadata["no_decode_fn"] = (
                    self._token_decode_fn is None)
        except Exception as e:
            logger.warning("Transformer阶段异常: %s", e)
        return step

    def _phase_token_feedback(self) -> LoopStep:
        step = LoopStep(phase=LoopPhase.TOKEN_FEEDBACK,
                        tick=self._tick, timestamp=time.time())
        if not self._latest_tokens:
            step.metadata["feedback"] = "no_tokens"
            return step

        try:
            signal_before = CognitiveSignal(
                energy=self._cognitive_signal.energy,
                entropy=self._cognitive_signal.entropy,
                attention=self._cognitive_signal.attention,
                frequency_peak=self._cognitive_signal.frequency_peak,
                coherence=self._cognitive_signal.coherence,
                amplitude=self._cognitive_signal.amplitude,
                phase=self._cognitive_signal.phase)

            feedback_vec = self.feedback.build_feedback_vector(
                self._latest_tokens, self._vocab_embed_fn)

            self._matrix = self.feedback.inject_into_matrix(
                self._matrix, feedback_vec)

            if self._signal_extract_fn is not None:
                sig = self._signal_extract_fn(self._matrix)
                if isinstance(sig, dict):
                    self._cognitive_signal = CognitiveSignal(**{
                        k: float(sig.get(k, getattr(self._cognitive_signal, k, 0.5)))
                        for k in ["energy", "entropy", "attention",
                                  "frequency_peak", "coherence", "amplitude", "phase"]
                    })
                elif isinstance(sig, CognitiveSignal):
                    self._cognitive_signal = sig
            else:
                self._cognitive_signal.entropy += 0.01

            self.feedback.record_feedback(
                self._tick, self._latest_tokens, signal_before, self._cognitive_signal)
            step.metadata["feedback"] = "applied"
            step.metadata["feedback_norm"] = round(
                float(np.linalg.norm(feedback_vec)), 4)
        except Exception as e:
            logger.warning("Token反馈阶段异常: %s", e)
            step.metadata["feedback"] = f"error:{e}"
        return step

    def run_loop(self, max_ticks: int = 1) -> List[LoopStep]:
        steps: List[LoopStep] = []
        for _ in range(max_ticks):
            step = self._step()
            steps.append(step)
        return steps

    def inject_direct(self, observation: np.ndarray,
                      token_ids: Optional[List[int]] = None) -> Dict[str, Any]:
        if observation is not None:
            obs_flat = observation.flatten()[:self._matrix.shape[0]]
            self._matrix[:, 0] = np.pad(obs_flat,
                                        (0, self._matrix.shape[0] - len(obs_flat)))
        if token_ids:
            self._latest_tokens = token_ids
            self._phase_token_feedback()
        self._tick += 1
        return self.get_signal_snapshot()

    def get_signal_snapshot(self) -> Dict[str, Any]:
        return {
            "tick": self._tick,
            "phase": self._phase.value,
            "signal": self._cognitive_signal.to_dict(),
            "matrix_shape": self._matrix.shape,
            "matrix_mean": round(float(np.mean(self._matrix)), 4),
            "matrix_std": round(float(np.std(self._matrix)), 4),
            "activated_concepts": self.kg_bridge.get_activated_concepts(),
            "latest_token_count": len(self._latest_tokens),
            "total_loops": self.total_loops,
            "avg_latency_ms": round(
                self._cumulative_latency / max(self.total_loops, 1), 2),
        }

    def get_feedback_report(self) -> Dict[str, Any]:
        return {
            "total_feedback_events": len(self.feedback.get_history()),
            "recent_feedback": self.feedback.get_history()[-5:],
            "kg_bridge": self.kg_bridge.get_bridge_stats(),
        }

    def get_full_status(self) -> Dict[str, Any]:
        return {
            **self.get_signal_snapshot(),
            **self.get_feedback_report(),
            "total_tick_loops": self.total_loops,
        }
