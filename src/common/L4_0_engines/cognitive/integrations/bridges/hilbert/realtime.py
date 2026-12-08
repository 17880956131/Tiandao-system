# -*- coding: utf-8 -*-
"""
Hilbert 实时注入桥 v1.0 — 希尔伯特量子空间包裹控制认知意识矩阵

核心职责:
  量子希尔伯特空间对认知意识矩阵的实时包裹控制。

  在多模态实时推理训练学习中, Hilbert 空间作为"量子意识外衣"包裹
  CognitiveConsciousnessMatrix, 提供三个维度的稳定性控制:

  1. 态包裹 (State Wrapping):
     sensory → Hilbert encode_superposition → evolve(dt) → |ψ(t)⟩
     → 量子叠加态作为认知态的上层表示

  2. 退相干控制 (Decoherence Control):
     coherence = Tr(ρ²中非对角) → 认知有序度
     coherence > 0.8 → 过于有序 (收敛僵化) → 施加退相干噪声
     coherence < 0.3 → 过于混沌 → 施加重整(renormalize)束缚

  3. 稳定性补偿 (Stability Compensation):
     Lyapunov V = (coherence - target)² + entropy + (1-purity)
     V > 阈值 → Hilbert 紧急校正 → 认知矩阵重置或回退

架构:
  感知输入 (camera/audio/screen/desktop/agent)
    │
    ├──► CognitiveConsciousnessMatrix.update(sensory)
    │       FFT频率谱 + tanh能量
    │
    └──► HilbertRealtimeBridge.feed(sensory)  ← 新增实时通道
          │
          ├── 自动注册概念 (无监督: sensory中活跃维度→基矢)
          ├── encode_superposition(weights)
          ├── evolve(dt=τ)  幺正演化
          ├── coherence/entropy/purity 三维指标
          │
          ├── decoherence_control: 过序→加噪声, 过混沌→重整
          └── stability_signal: Lyapunov V + 退相干系数
                │
                ▼
          调制认知矩阵更新幅度:
            consciousness_energy *= hilbert_stability_factor

与现有模块关系:
  - 不替代 TrainableConsciousnessBridge (训练时的PyTorch桥)
  - 是独立的 NumPy 层, 可在任何线程/进程中调用
  - 通过 learn_orchestrator._hilbert_bridge 属性访问
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ._types import HilbertInjectionResult

logger = get_logger("hilbert_bridge")


class HilbertRealtimeBridge(BaseModule):
    def __init__(self,
                 hilbert_dim: int = 64,
                 evo_dt: float = 0.05,
                 coherence_target: float = 0.65,
                 coherence_low: float = 0.3,
                 coherence_high: float = 0.85,
                 stability_threshold: float = 5.0,
                 history_size: int = 200):
        self._hilbert = None
        self._hilbert_dim = hilbert_dim
        self._evo_dt = evo_dt
        self._coherence_target = coherence_target
        self._coherence_low = coherence_low
        self._coherence_high = coherence_high
        self._stability_threshold = stability_threshold
        self._history_size = history_size

        self._concept_count = 0
        self._max_concepts = hilbert_dim - 8
        self._recent_registrations: List[str] = []
        self._reserve_indices = set()

        self._coherence_history: List[float] = []
        self._entropy_history: List[float] = []
        self._purity_history: List[float] = []
        self._stability_history: List[float] = []
        self._last_result: Optional[HilbertInjectionResult] = None
        self._step = 0

        self._decoherence_count = 0
        self._renormalize_count = 0
        self._alert_count = 0

        self._stability_ema: float = 0.85
        self._ema_alpha: float = 0.92

        self._init_hilbert()

    def _init_hilbert(self):
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            _reg = ConsciousnessRegistry.get_instance()
            if _reg is not None and _reg.ok:
                # 全局意识空间统一：投影空间（register_only 概念基统一）
                self._hilbert = _reg.create_projected_space(
                    "hilbert_realtime_bridge", self._hilbert_dim, "register_only", None)
            else:
                from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
                self._hilbert = HilbertConsciousnessSpace(dim=self._hilbert_dim)

            self._hilbert.register_concept("_system",    np.random.randn(self._hilbert_dim) * 0.05, prior_weight=0.3)
            self._hilbert.register_concept("_observer",  np.random.randn(self._hilbert_dim) * 0.05, prior_weight=0.25)
            self._hilbert.register_concept("_perception", np.random.randn(self._hilbert_dim) * 0.05, prior_weight=0.4)
            self._hilbert.register_concept("_cognition",  np.random.randn(self._hilbert_dim) * 0.05, prior_weight=0.35)
            self._hilbert.register_concept("_action",     np.random.randn(self._hilbert_dim) * 0.05, prior_weight=0.3)

            self._reserve_indices.update(range(5))
            self._concept_count = 5

            logger.info("Hilbert实时桥就绪: dim=%d evo_dt=%.3f target=%.2f",
                        self._hilbert_dim, self._evo_dt, self._coherence_target)
        except Exception as e:
            logger.warning("Hilbert初始化失败: %s", e)
            self._hilbert = None

    @property
    def is_ready(self) -> bool:
        return self._hilbert is not None

    @property
    def last_coherence(self) -> float:
        return self._last_result.coherence if self._last_result else 0.5

    @property
    def stability_factor(self) -> float:
        return self._stability_ema

    def feed(self, sensory_input: np.ndarray,
             concept_label: str = "",
             dt: Optional[float] = None,
             attributes: Optional[Dict[str, str]] = None
             ) -> HilbertInjectionResult:
        t0 = time.time()

        if self._hilbert is None:
            return HilbertInjectionResult(
                coherence=0.5, entropy=0.3, purity=1.0,
                lyapunov_v=0.0, stability_factor=1.0,
                decoherence_applied=False, renormalize_applied=False,
                born_top_concept="_system", born_top_probability=1.0,
                dt_ms=0.0)

        self._step += 1
        evo_dt = dt if dt is not None else self._evo_dt

        sensory_flat = sensory_input.flatten().astype(np.float64)

        current_coh = float(self._hilbert.coherence()) if self._last_result else 0.5
        if current_coh > self._coherence_high:
            evo_dt = evo_dt * 0.3
        elif current_coh > 0.75:
            evo_dt = evo_dt * 0.5

        concept_registered = self._auto_register_concepts(
            sensory_flat, concept_label, attributes)

        weights = self._sensory_to_weights(sensory_flat)

        psi = self._hilbert.encode_superposition(weights)
        self._hilbert._state_vec = psi
        self._hilbert.evolve(dt=evo_dt)

        tr_val = np.trace(self._hilbert._density_mat).real
        if abs(tr_val - 1.0) > 0.01:
            self._hilbert._density_mat = self._hilbert._density_mat / max(tr_val, 1e-9)

        coherence = float(self._hilbert.coherence())
        entropy = float(self._hilbert.entropy())
        purity = float(self._hilbert.purity())

        decoherence_applied = False
        renormalize_applied = False

        if coherence > self._coherence_high:
            self._apply_decoherence()
            decoherence_applied = True
            self._decoherence_count += 1
            coherence = float(self._hilbert.coherence())
            if coherence > self._coherence_high:
                extra_decay = float(np.exp(-(coherence - self._coherence_high) * 2.0))
                diag = np.diag(np.diag(self._hilbert._density_mat))
                off_diag = self._hilbert._density_mat - diag
                self._hilbert._density_mat = diag + off_diag * extra_decay
                tr = np.trace(self._hilbert._density_mat).real
                if abs(tr - 1.0) > 0.001:
                    self._hilbert._density_mat = self._hilbert._density_mat / max(tr, 1e-9)
                coherence = float(self._hilbert.coherence())

        elif coherence < self._coherence_low:
            self._apply_renormalize()
            renormalize_applied = True
            self._renormalize_count += 1
            coherence = float(self._hilbert.coherence())
            entropy = float(self._hilbert.entropy())
            purity = float(self._hilbert.purity())

        lyapunov_v = self._compute_lyapunov(coherence, entropy, purity)

        if lyapunov_v > self._stability_threshold:
            self._alert_count += 1
            logger.warning("[Hilbert] Lyapunov V=%.3f > threshold=%.1f (alert #%d)",
                           lyapunov_v, self._stability_threshold, self._alert_count)

        stability_factor = self._compute_stability_factor(coherence, entropy, purity)

        self._coherence_history.append(coherence)
        self._entropy_history.append(entropy)
        self._purity_history.append(purity)
        self._stability_history.append(stability_factor)
        for h in [self._coherence_history, self._entropy_history,
                   self._purity_history, self._stability_history]:
            if len(h) > self._history_size:
                h[:] = h[-self._history_size:]

        self._stability_ema = (self._ema_alpha * self._stability_ema +
                               (1 - self._ema_alpha) * stability_factor)

        born_probs = self._hilbert.born_probabilities()
        top_concept = list(born_probs.keys())[0] if born_probs else "_system"
        top_probability = float(list(born_probs.values())[0]) if born_probs else 1.0

        result = HilbertInjectionResult(
            coherence=coherence,
            entropy=entropy,
            purity=purity,
            lyapunov_v=lyapunov_v,
            stability_factor=stability_factor,
            decoherence_applied=decoherence_applied,
            renormalize_applied=renormalize_applied,
            born_top_concept=top_concept,
            born_top_probability=top_probability,
            dt_ms=(time.time() - t0) * 1000,
            diagnostics={
                "step": self._step,
                "concept_count": self._concept_count,
                "concept_registered": concept_registered,
                "decoherence_total": self._decoherence_count,
                "renormalize_total": self._renormalize_count,
                "alert_total": self._alert_count,
                "stability_ema": self._stability_ema,
            },
        )

        self._last_result = result
        return result

    def get_stability_modulation(self) -> float:
        return self._stability_ema

    def get_hilbert_state(self) -> Dict[str, Any]:
        if self._hilbert is None:
            return {"status": "hilbert_not_ready"}
        snapshot = self._hilbert.get_state_snapshot()
        result = self._last_result.to_dict() if self._last_result else {}
        return {
            **snapshot,
            **result,
            "stability_ema": round(self._stability_ema, 4),
            "decoherence_count": self._decoherence_count,
            "renormalize_count": self._renormalize_count,
            "alert_count": self._alert_count,
            "step": self._step,
        }

    # ── 内部方法 ──

    def _auto_register_concepts(self, sensory_flat: np.ndarray,
                                concept_label: str,
                                attributes: Optional[Dict[str, str]]) -> bool:
        registered = False

        if concept_label and concept_label not in self._recent_registrations:
            if self._concept_count < self._max_concepts:
                embedding = sensory_flat
                if len(embedding) > self._hilbert_dim:
                    embedding = embedding[:self._hilbert_dim]
                elif len(embedding) < self._hilbert_dim:
                    embedding = np.pad(embedding, (0, self._hilbert_dim - len(embedding)), mode='constant')
                else:
                    embedding = embedding.copy() * 0.1

                self._hilbert.register_concept(
                    concept_label,
                    embedding=embedding.astype(np.float64),
                    prior_weight=0.5)
                self._concept_count += 1
                self._recent_registrations.append(concept_label)
                if len(self._recent_registrations) > 200:
                    self._recent_registrations = self._recent_registrations[-100:]
                registered = True

                if attributes:
                    for attr_k, attr_v in attributes.items():
                        attr_name = f"{attr_k}::{attr_v}"
                        if self._concept_count < self._max_concepts:
                            self._hilbert.register_concept(
                                attr_name,
                                embedding=(sensory_flat[:self._hilbert_dim] * 0.05).astype(np.float64),
                                prior_weight=0.25)
                            self._concept_count += 1

        top_activations = np.argsort(np.abs(sensory_flat))[::-1][:5]
        for idx in top_activations:
            if self._concept_count >= self._max_concepts:
                break
            if idx in self._reserve_indices:
                continue
            concept_name = f"dim_{idx}"
            if concept_name not in self._recent_registrations:
                emb = np.zeros(self._hilbert_dim, dtype=np.float64)
                emb[idx % self._hilbert_dim] = float(abs(sensory_flat[idx]))
                self._hilbert.register_concept(concept_name, embedding=emb, prior_weight=0.15)
                self._concept_count += 1
                self._recent_registrations.append(concept_name)
                registered = True
                break

        return registered

    def _sensory_to_weights(self, sensory_flat: np.ndarray) -> Dict[str, float]:
        weights: Dict[str, float] = {}
        indices = self._hilbert._basis if self._hilbert else {}
        for name, idx in indices.items():
            if idx < len(sensory_flat):
                w = float(abs(sensory_flat[idx]))
                if w > 0.001:
                    weights[name] = w
            else:
                weights[name] = 0.01
        if not weights:
            weights["_system"] = 0.5
        total = sum(weights.values())
        if total > 1e-9:
            weights = {k: v / total for k, v in weights.items()}
        return weights

    def _apply_decoherence(self):
        density = self._hilbert._density_mat
        diag = np.diag(np.diag(density))
        off_diag = density - diag

        excess = max(0.0, float(self._hilbert.coherence()) - self._coherence_high)
        decoherence_strength = float(np.tanh(excess * 0.5)) * 0.3 + 0.1

        noise_scale = 0.005 * (1.0 + excess * 0.2)
        noise = np.random.randn(self._hilbert_dim, self._hilbert_dim) * noise_scale
        noise_dm = (noise + noise.T).astype(np.complex128) * noise_scale * 0.1
        self._hilbert._density_mat = density - noise_dm

        diag2 = np.diag(np.diag(self._hilbert._density_mat))
        off_diag2 = self._hilbert._density_mat - diag2
        self._hilbert._density_mat = diag2 + off_diag2 * (1.0 - decoherence_strength)

        eigvals, eigvecs = np.linalg.eigh(self._hilbert._density_mat)
        eigvals = np.maximum(eigvals.real, 0.0)
        eigvals = eigvals / (np.sum(eigvals) + 1e-12)
        self._hilbert._density_mat = eigvecs @ np.diag(eigvals) @ eigvecs.conj().T

        max_idx = np.argmax(eigvals)
        self._hilbert._state_vec = eigvecs[:, max_idx]
        self._hilbert._state_vec = _ensure_normalized(self._hilbert._state_vec)

    def _apply_renormalize(self):
        self._hilbert._state_vec = _ensure_normalized(self._hilbert._state_vec)
        rho = np.outer(self._hilbert._state_vec, self._hilbert._state_vec.conj())
        self._hilbert._density_mat = 0.7 * self._hilbert._density_mat + 0.3 * rho
        eigvals, eigvecs = np.linalg.eigh(self._hilbert._density_mat)
        max_idx = np.argmax(eigvals)
        self._hilbert._state_vec = eigvecs[:, max_idx]
        self._hilbert._state_vec = _ensure_normalized(self._hilbert._state_vec)

    def _compute_lyapunov(self, coherence, entropy, purity) -> float:
        dc = coherence - self._coherence_target
        return float(dc * dc + abs(entropy) + (1.0 - purity) * 0.5)

    def _compute_stability_factor(self, coherence, entropy, purity) -> float:
        dc = abs(coherence - self._coherence_target)
        coherence_score = float(np.exp(-dc * 5.0))
        entropy_score = float(np.exp(-abs(entropy - 0.35) * 3.0))
        purity_score = purity
        return float(np.clip(
            coherence_score * 0.4 + entropy_score * 0.3 + purity_score * 0.3,
            0.1, 1.0))

    def get_history_stats(self) -> Dict[str, Any]:
        if not self._coherence_history:
            return {"samples": 0}
        return {
            "samples": len(self._coherence_history),
            "coherence_mean": round(float(np.mean(self._coherence_history[-100:])), 4),
            "coherence_std": round(float(np.std(self._coherence_history[-100:])), 4),
            "entropy_mean": round(float(np.mean(self._entropy_history[-100:])), 4),
            "stability_mean": round(float(np.mean(self._stability_history[-100:])), 4),
            "stability_ema": round(self._stability_ema, 4),
            "decoherence_count": self._decoherence_count,
            "renormalize_count": self._renormalize_count,
            "alert_count": self._alert_count,
        }


def _ensure_normalized(vec: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.vdot(vec, vec).real)
    if norm > 1e-12:
        return vec / norm
    return vec
