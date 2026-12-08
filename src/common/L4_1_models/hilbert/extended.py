# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
r"""
希尔伯特意识空间扩展 — EMA累积记忆 + 多通道内积桥 + PyTorch可训练接口

依赖: hilbert_consciousness_space.py (已有, 661行, 不再修改)
本模块以组合/继承方式扩展基础模块, 不修改原文件。

三项优化来源:
  1. EMA累积记忆    → 从TF MemoryLayer累加器模式提炼, 信号随时间衰减
  2. 多通道内积桥     → 从多认知单元Dot(axes=1)交互提炼, 跨域概念耦合
  3. PyTorch可训练    → 从Keras端到端fit()提炼, 纯torch可微哈密顿演化

设计原则:
  - 单文件 ≤ 500 行
  - 禁止硬编码跨模块导入
  - 延迟导入(PyTorch/numpy均在函数内import)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.hilbert.consciousness_space import (
    CognitiveHilbertBridge, HilbertConsciousnessSpace,
)

logger = logging.getLogger("HilbertExt")

# ============================================================
# 1. ExtendedHilbertSpace — EMA 累积记忆
# ============================================================


class ExtendedHilbertSpace(BaseModule):
    r"""
    在 HilbertConsciousnessSpace 基础上添加 EMA 累积记忆。

    TF MemoryLayer 的可取之处:
      - 每次 call() 不重置记忆, 累积输入
      - 持久化信号, 适合长期认知沉淀

    本实现增强:
      - EMA 衰减: mem(t+1) = α·mem(t) + (1-α)·input
      - 多槽位: 支持多个独立的记忆通道(如视觉/语言/推理)
      - 时间戳: 每个槽位记录最后更新时间, 年龄衰减
    """

    def __init__(self, dim: int = 64, ema_decay: float = 0.9):
        self.dim = dim
        self._ema_decay = ema_decay

        self._base = HilbertConsciousnessSpace(dim=dim)
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            _reg = ConsciousnessRegistry.get_instance()
            if _reg is not None and _reg.ok:
                # 全局意识空间统一：投影空间（register_only 概念基统一）
                self._base = _reg.create_projected_space(
                    "extended_hilbert", dim, "register_only", None)
        except Exception as e:
            logger.warning("__init__ 执行失败: %s", e)

        self._accumulated: Dict[str, np.ndarray] = {}
        self._last_update: Dict[str, float] = {}
        self._decays: Dict[str, float] = {}

    def __getattr__(self, name: str) -> Any:
        if name == "_base":
            raise AttributeError(name)
        try:
            return object.__getattribute__(self, name)
        except AttributeError as e:
            logger.warning("__getattr__ 执行失败: %s", e)
            return getattr(self._base, name)

    # ── 累积记忆 API ──

    def accumulate_signal(
        self,
        slot: str,
        signal: np.ndarray,
        decay: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        alpha = decay if decay is not None else self._ema_decay
        self._decays[slot] = alpha

        if signal.size != self.dim:
            signal = self._resize_signal(signal)

        if slot not in self._accumulated:
            self._accumulated[slot] = signal.copy().astype(np.float64)
        else:
            prev = self._accumulated[slot]
            self._accumulated[slot] = alpha * prev + (1.0 - alpha) * signal

        import time
        self._last_update[slot] = time.time()

        age_factor = self._signal_age_factor(slot)
        return self._accumulated[slot].copy(), age_factor

    def decay_all(self, dt: float = 1.0) -> None:
        factor = np.exp(-dt / 60.0)
        for slot in self._accumulated:
            self._accumulated[slot] *= factor

    def get_accumulated(self, slot: str) -> Optional[np.ndarray]:
        return self._accumulated.get(slot)

    def get_accumulated_weights(self) -> Dict[str, float]:
        norms = {}
        for name, vec in self._accumulated.items():
            nrm = float(np.linalg.norm(vec))
            norms[name] = nrm / (1.0 + nrm)
        return norms

    def _resize_signal(self, signal: np.ndarray) -> np.ndarray:
        flat = signal.flatten().astype(np.float64)
        if flat.size >= self.dim:
            return flat[:self.dim]
        out = np.zeros(self.dim, dtype=np.float64)
        out[:flat.size] = flat
        return out

    def _signal_age_factor(self, slot: str) -> float:
        import time
        if slot not in self._last_update:
            return 1.0
        elapsed = time.time() - self._last_update[slot]
        return float(np.exp(-elapsed / 300.0))


# ============================================================
# 2. MultiChannelCognitiveBridge — 多通道内积交互
# ============================================================


class MultiChannelCognitiveBridge(BaseModule):
    r"""
    多通道认知桥 — 不同概念域独立Hilbert空间 + 跨域内积耦合

    TF 多认知单元的可取之处:
      - 多个独立单元编码不同概念域(颜色/形状/功能)
      - 单元间内积(Dot)捕获跨域相互作用

    本实现:
      - 每通道独立的 HilbertConsciousnessSpace
      - cross_channel_overlap: Bhattacharyya系数度量跨域概率相似度
      - cross_consistency: 平均跨通道重叠度
    """

    def __init__(self, hilbert_dim: int = 32, entity_dim: int = 128):
        self._dim = hilbert_dim
        self._entity_dim = entity_dim

        self._channels: Dict[str, CognitiveHilbertBridge] = {}
        self._master = CognitiveHilbertBridge(hilbert_dim=hilbert_dim,
                                               entity_dim=entity_dim)

    def add_channel(self, name: str, seed_concepts: Optional[List[str]] = None,
                    dim: Optional[int] = None) -> Any:
        ch_dim = dim or self._dim
        bridge = CognitiveHilbertBridge(hilbert_dim=ch_dim,
                                         entity_dim=self._entity_dim)
        if seed_concepts:
            for c in seed_concepts:
                bridge.H.register_concept(c)
        self._channels[name] = bridge
        logger.info("[MultiChannel] +%s (dim=%d, concepts=%d)",
                    name, ch_dim, len(seed_concepts or []))
        return bridge

    def get_channel(self, name: str) -> Optional[Any]:
        return self._channels.get(name)

    def cross_channel_overlap_matrix(self) -> np.ndarray:
        n = len(self._channels)
        names = list(self._channels.keys())
        overlap = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                pi = self._channels[names[i]].H.born_probabilities()
                pj = self._channels[names[j]].H.born_probabilities()
                overlap[i, j] = self._bhattacharyya(pi, pj)
        return overlap

    def cross_channel_consistency(self) -> float:
        n = len(self._channels)
        if n < 2:
            return 1.0
        mat = self.cross_channel_overlap_matrix()
        upper = [mat[i, j] for i in range(n) for j in range(i + 1, n)]
        return float(np.mean(upper)) if upper else 1.0

    def multi_channel_inject(
        self, channel: str, label: str, confidence: float,
        **kwargs,
    ) -> Dict[str, Any]:
        bridge = self._channels.get(channel, self._master)
        result = bridge.inject_detection(label, confidence, **kwargs)
        result["channel"] = channel
        result["cross_consistency"] = round(self.cross_channel_consistency(), 4)
        return result

    def to_unified_cognitive_matrix(self) -> Dict[str, Any]:
        master_cm = self._master.to_cognitive_matrix()
        channels_cm = {}
        for name, bridge in self._channels.items():
            channels_cm[name] = bridge.to_cognitive_matrix()

        return {
            "master": master_cm,
            "channels": channels_cm,
            "cross_channel_overlap": self.cross_channel_overlap_matrix().tolist(),
            "cross_consistency": round(self.cross_channel_consistency(), 4),
        }

    @staticmethod
    def _bhattacharyya(p: Dict[str, float],
                       q: Dict[str, float]) -> float:
        common = set(p) & set(q)
        if not common:
            return 0.0
        bc = sum(np.sqrt(p[key] * q[key]) for key in common)
        return float(bc)

    @property
    def master(self):
        return self._master


# ============================================================
# 3. HilbertTorchModule — PyTorch 可微希尔伯特空间
# ============================================================


class HilbertTorchModule(BaseModule):
    r"""
    PyTorch 可微希尔伯特意识空间 — 完全 autograd 兼容。

    关键设计:
      - 哈密顿量 H = C @ C^T + diag(biases)  低秩分解保证对称/厄米
      - 幺正演化 U = exp(-iH*dt)  通过 torch.linalg.eigh 实现(可微)
      - Born 概率 = |ψ_i|²  基于可微态矢
      - 损失可反向传播到 hamiltonian_couplings 和 concept_biases

    可训练参数:
      - hamiltonian_couplings: (dim, rank) 低秩耦合矩阵
      - concept_biases: (dim,) 概念先验偏置
    """

    def __init__(self, hilbert_dim: int = 64, learning_rate: float = 1e-3,
                 rank: int = 8, device: str = "cpu"):
        self._dim = hilbert_dim
        self._lr = learning_rate
        self._rank = rank
        self._device = device

        import torch
        self._nn = torch.nn
        self._t = torch

        self._hs = HilbertConsciousnessSpace(dim=hilbert_dim)
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            _reg = ConsciousnessRegistry.get_instance()
            if _reg is not None and _reg.ok:
                # 全局意识空间统一：投影空间（register_only 概念基统一）
                self._hs = _reg.create_projected_space(
                    "extended_hilbert", hilbert_dim, "register_only", None)
        except Exception as e:
            logger.warning("__init__ 执行失败: %s", e)

        # 低秩哈密顿量: H = C @ C^T + diag(biases)
        self._hamiltonian_couplings = self._nn.Parameter(
            self._t.randn(hilbert_dim, rank, device=device) * 0.5,
        )
        self._concept_biases = self._nn.Parameter(
            self._t.ones(hilbert_dim, device=device) * 0.1,
        )
        self._optimizer = self._t.optim.Adam(
            [self._hamiltonian_couplings, self._concept_biases],
            lr=self._lr,
        )

    # ── 纯 torch 哈密顿演化 ──

    def _hamiltonian_torch(self) -> "torch.Tensor":
        C = self._hamiltonian_couplings
        H = C @ C.T
        H = H + self._t.diag(self._concept_biases)
        # 数值稳定: 微小满秩项防止 eig 退化
        d = H.shape[0]
        H = H + self._t.eye(d, device=H.device, dtype=H.dtype) * 1e-3
        return H

    def _unitary_torch_safe(self, dt: float = 0.5
                            ) -> Tuple[Optional["torch.Tensor"], bool]:
        try:
            U = self._unitary_torch(dt)
            if self._t.isnan(U).any() or self._t.isinf(U).any():
                return None, False
            return U, True
        except Exception as e:
            logger.warning("_unitary_torch_safe 执行失败: %s", e)
            return None, False

    def _unitary_torch(self, dt: float = 0.5) -> "torch.Tensor":
        H = self._hamiltonian_torch()
        eigenvalues, eigenvectors = self._t.linalg.eigh(H)
        ev = self._t.complex(eigenvectors,
                             self._t.zeros_like(eigenvectors))
        phase = self._t.exp(-1j * eigenvalues * dt)
        U = ev @ self._t.diag(phase) @ ev.conj().T
        return U

    def _encode_input_torch(self, features: np.ndarray) -> "torch.Tensor":
        flat = features.flatten().astype(np.float64)
        if flat.size >= self._dim:
            encoded = flat[:self._dim]
        else:
            encoded = np.pad(flat, (0, self._dim - flat.size))
        psi_real = self._t.tensor(encoded, dtype=self._t.float32,
                                  device=self._device)
        psi = self._t.complex(
            psi_real / (psi_real.norm() + 1e-12),
            self._t.zeros_like(psi_real),
        )
        return psi

    # ── 前向传播 ──

    def forward(self,
                input_features: Optional[np.ndarray] = None,
                dt: float = 0.5) -> Dict[str, Any]:
        if input_features is not None:
            psi_t = self._encode_input_torch(input_features)
        else:
            psi_t = self._t.zeros(self._dim, dtype=self._t.complex64,
                                  device=self._device)
            psi_t[0] = 1.0 + 0.0j

        _, U_ok = self._unitary_torch_safe(dt)
        if not U_ok:
            return {"born_tensor": self._t.ones(self._dim) / self._dim,
                    "entropy": 3.5, "psi_norm": 1.0}

        U = self._unitary_torch(dt)
        psi_t = U @ psi_t
        nrm = psi_t.norm()
        if nrm > 0:
            psi_t = psi_t / nrm

        probs_t = psi_t.real ** 2 + psi_t.imag ** 2
        entropy_t = self._entropy_torch(probs_t)

        with self._t.no_grad():
            psi_np = psi_t.detach().cpu().numpy()
            self._hs._state_vec = psi_np.astype(np.complex128)

        return {
            "psi_norm": float(nrm.detach().cpu()),
            "entropy": float(entropy_t.detach().cpu()),
            "born_tensor": probs_t,
        }

    @staticmethod
    def _entropy_torch(probs):
        eps = 1e-12
        return -(probs.clamp(min=eps).log() * probs.clamp(min=eps)).sum()

    # ── 训练 ──

    def train_step(self, input_features: np.ndarray,
                   target_probs: Optional[Dict[str, float]] = None
                   ) -> float:
        result = self.forward(input_features)
        probs_t = result["born_tensor"]

        if target_probs:
            loss = self._target_loss(probs_t, target_probs)
        else:
            loss = self._entropy_torch(probs_t)
        # L2 正则化防止梯度爆炸
        reg = (self._hamiltonian_couplings ** 2).sum() * 0.001
        loss = loss + reg

        if not self._t.isfinite(loss):
            return 0.0

        self._optimizer.zero_grad()
        loss.backward()
        self._t.nn.utils.clip_grad_norm_(
            [self._hamiltonian_couplings, self._concept_biases], max_norm=1.0)
        self._optimizer.step()
        return float(loss.item())

    def _target_loss(self, probs_t, target: Dict[str, float]):
        target_vec = self._t.zeros(self._dim, device=self._device)
        for name, val in target.items():
            idx = self._hs._basis.get(name)
            if idx is not None and idx < self._dim:
                target_vec[idx] = float(val)
        total = target_vec.sum()
        if total > 0:
            target_vec = target_vec / total
        return self._nn.functional.mse_loss(probs_t, target_vec)

    def train_epoch(self, data: List[Tuple[np.ndarray,
                    Optional[Dict[str, float]]]],
                    verbose: bool = True) -> float:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        total_loss = 0.0
        for features, target in data:
            loss = self.train_step(features, target)
            total_loss += loss
        avg = total_loss / max(len(data), 1)
        if verbose:
            logger.info("[HilbertTorch] epoch_loss=%.4f", avg)
        return avg

    def to_state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "hamiltonian_couplings":
                self._hamiltonian_couplings.detach().cpu().numpy(),
            "concept_biases":
                self._concept_biases.detach().cpu().numpy(),
        }

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        self._hamiltonian_couplings.data.copy_(
            self._t.tensor(state["hamiltonian_couplings"]))
        self._concept_biases.data.copy_(
            self._t.tensor(state["concept_biases"]))

    @property
    def hilbert_space(self):
        return self._hs


# ============================================================
# 4. 便捷入口
# ============================================================


def create_extended_hilbert(
    dim: int = 64,
    channels: Optional[List[str]] = None,
    seed_concepts: Optional[List[str]] = None,
    ema_decay: float = 0.9,
) -> Tuple[ExtendedHilbertSpace, MultiChannelCognitiveBridge]:
    ext = ExtendedHilbertSpace(dim=dim, ema_decay=ema_decay)
    if seed_concepts:
        for c in seed_concepts:
            ext.register_concept(c)

    bridge = MultiChannelCognitiveBridge(hilbert_dim=dim)
    if channels:
        for ch in channels:
            bridge.add_channel(ch, seed_concepts=seed_concepts[:5]
                               if seed_concepts else None)

    logger.info("[HilbertExt] 已创建: dim=%d channels=%d concepts=%d",
                dim, len(bridge._channels), len(seed_concepts or []))
    return ext, bridge


__all__ = [
    "ExtendedHilbertSpace",
    "MultiChannelCognitiveBridge",
    "HilbertTorchModule",
    "create_extended_hilbert",
]
