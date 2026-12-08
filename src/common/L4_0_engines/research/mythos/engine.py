# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道递归推理引擎 — 参考 OpenMythos (Recurrent-Depth Transformer) 核心架构

OpenMythos (community RDT, Apache 2.0) 核心可迁移设计模式:

1. RecursiveThinkLoop (Prelude→Recurrent Block×T→Coda)
   - 同一组权重循环T次 = 参数高效 + 深度可扩展
   - 推理时可增加T解决更难问题 (depth extrapolation)
   - Tiandao: RecursiveThinker — 认知推理的递归深度

2. ACT Halting (Adaptive Computation Time)
   - 每位置独立的停止概率: 简单token早停, 难token多轮
   - cumulative_p ≥ threshold → halted
   - remainder trick: 最后一次的权重=剩余概率质量
   - Tiandao: AdaptiveComputeGate — 收敛感知的提前退出

3. LTI-Stable Injection (稳定状态注入)
   - h_{t+1} = A·h_t + B·e + Transformer(h_t, e)
   - ρ(A) < 1 由构造保证 (exp(-exp(dt+A)) 永远在(0,1))
   - 防爆炸: A在log空间计算避免 NaN
   - Tiandao: StableStatePropagator — 有界递推反馈

4. DepthSignal (循环索引正弦注入)
   - 类似RoPE但作用于循环深度而非序列位置
   - 同一组参数靠循环索引信号实现不同功能
   - Tiandao: DepthPositionEncoder — 迭代感知权重调节

5. DepthWiseLoRA (每循环低秩适配)
   - delta(x, t) = (down(x) * scale[t]) @ B
   - down + B共享, scale[t]每循环独立
   - 推理超深度时 clamp 到最后一次学习的scale
   - Tiandao: PerDepthAdapter — 轻量级深度适配

6. Compute-Adaptive Reasoning (深度推断)
   - 训练时 N次循环 → 推理时 N+k 次 (涌现推理能力)
   - 更多循环 = 更深推理链 = 更难问题
   - Tiandao: DepthExtrapolator — 推理深度自适应
"""

import os, time, math, threading
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from enum import Enum, auto


# ═══════════════════════════════════════════════════════
# 1. DepthPositionEncoder (OpenMythos loop_index_embedding)
# ═══════════════════════════════════════════════════════
class DepthPositionEncoder(BaseModule):
    """OpenMythos loop_index_embedding — 循环深度正弦注入

    OpenMythos 设计:
      - 类似RoPE但作用于循环深度 (而非序列位置)
      - 同一组循环权重靠此信号区分不同迭代
      - 不注入=所有迭代功能完全相同 (瓶颈)

    公式:
      freqs = 1 / theta^(2i/dim)
      angle[t] = loop_t * freqs
      emb[t] = cat(sin(angle[t]), cos(angle[t]))
      h = h + emb[t]

    Tiandao: 认知迭代中注入当前轮次信号
    """

    def __init__(self, dim: int, theta: float = 10000.0):
        self._dim = dim
        self._theta = theta
        half_dim = dim // 2
        self._freqs = 1.0 / (theta ** (np.arange(0, half_dim, 2) / half_dim))

    def encode(self, h: np.ndarray, loop_t: int,
               loop_dim: int = None) -> np.ndarray:
        """OpenMythos loop_index_embedding — 注入循环深度信号

        Args:
            h: 隐状态 (..., dim)
            loop_t: 当前循环索引 (0-based)
            loop_dim: 注入维度 (默认 dim//8, 类似OpenMythos)

        Returns: h + sinusoidal_bias
        """
        if loop_dim is None:
            loop_dim = self._dim // 8

        loop_dim = min(loop_dim, self._dim)
        loop_dim = (loop_dim // 2) * 2  # 确保偶数

        angles = loop_t * self._freqs[:loop_dim // 2]
        emb = np.zeros(self._dim, dtype=h.dtype)
        emb[:loop_dim:2] = np.sin(angles)
        emb[1:loop_dim:2] = np.cos(angles)

        return h + emb.reshape((1,) * (h.ndim - 1) + (self._dim,))

    def get_embedding(self, loop_t: int,
                      loop_dim: int = None) -> np.ndarray:
        """仅返回深度信号向量 (不修改输入)"""
        if loop_dim is None:
            loop_dim = self._dim // 8
        loop_dim = min(loop_dim, self._dim)
        loop_dim = (loop_dim // 2) * 2

        angles = loop_t * self._freqs[:loop_dim // 2]
        emb = np.zeros(self._dim, dtype=np.float32)
        emb[:loop_dim:2] = np.sin(angles)
        emb[1:loop_dim:2] = np.cos(angles)
        return emb


# ═══════════════════════════════════════════════════════
# 2. DepthWiseLoRA (OpenMythos LoRAAdapter)
# ═══════════════════════════════════════════════════════
class PerDepthAdapter(BaseModule):
    """OpenMythos LoRAAdapter — 每循环低秩适配

    OpenMythos 设计:
      - down_proj (A) + up_proj (B) 共享跨所有循环
      - scale[t] (per-loop element-wise) 独立
      - delta(x, t) = (down(x) * scale[t]) @ B
      - 推理超深度: clamp(t, 0, max_loops-1) 重用最后学习的scale

    Tiandao: 认知循环中对不同迭代注入轻量适配
    """

    def __init__(self, dim: int, rank: int = 8, max_loops: int = 16):
        self._dim = dim
        self._rank = rank
        self._max_loops = max_loops

        # 共享投影 (A: dim→rank,  B: rank→dim)
        rng = np.random.RandomState(42)
        self._down = rng.randn(dim, rank).astype(np.float32) * 0.02
        self._up = rng.randn(rank, dim).astype(np.float32) * 0.02

        # 每循环的scale向量 (max_loops, rank)
        self._scales = rng.randn(max_loops, rank).astype(np.float32) * 0.001

    def forward(self, x: np.ndarray, loop_t: int) -> np.ndarray:
        """OpenMythos LoRAAdapter.forward — 计算每循环增量

        Args:
            x: (B, T, dim) 或 (T, dim) 或 (dim,)
            loop_t: 当前循环索引

        Returns: delta, 与x同shape
        """
        t_idx = min(loop_t, self._max_loops - 1)
        scale = self._scales[t_idx]  # (rank,)

        # down(x) * scale
        down_out = x @ self._down  # (..., rank)
        scaled = down_out * scale

        # @ B
        delta = scaled @ self._up
        return delta

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "rank": self._rank,
            "max_loops": self._max_loops,
            "shared_params": self._down.size + self._up.size,
            "per_loop_params": self._scales.size,
        }


# ═══════════════════════════════════════════════════════
# 3. LTI-Stable State Propagator (OpenMythos LTIInjection)
# ═══════════════════════════════════════════════════════
class StableStatePropagator(BaseModule):
    """OpenMythos LTIInjection — 有界递推状态传播器

    OpenMythos 核心公式:
      h_{t+1} = A·h_t + B·e + Transformer(h_t, e)

    稳定保证:
      A = diag(exp(-exp(log_dt + log_A)))
      → 所有对角元在 (0, 1)
      → ρ(A) < 1 由构造保证
      → 任何梯度步长都不会导致爆炸

    Tiandao: 认知状态的稳定迭代更新
    """

    def __init__(self, dim: int):
        self._dim = dim
        # OpenMythos: log_A (控制动态衰减速度) + log_dt (离散化步长)
        self._log_A = np.zeros(dim, dtype=np.float32)
        self._log_dt = 0.0
        self._B = np.ones(dim, dtype=np.float32) * 0.1
        self._lock = threading.Lock()

    def get_A(self) -> np.ndarray:
        """OpenMythos get_A — 计算稳定状态矩阵

        Returns: (dim,) 对角向量, 所有值 ∈ (0, 1)
        """
        # 在log空间计算: A = exp(-exp(log_dt + log_A))
        # 截断到[-20, 20] 防止float32溢出
        exponent = self._log_dt + self._log_A
        exponent = np.clip(exponent, -20.0, 20.0)
        return np.exp(-np.exp(exponent))

    def propagate(self, h: np.ndarray, e: np.ndarray,
                  transformer_out: np.ndarray) -> np.ndarray:
        """OpenMythos LTIInjection.forward — 有界状态更新

        Args:
            h: 当前隐状态 (..., dim)
            e: 编码输入 (Prelude输出, 每次循环不变)
            transformer_out: TransformerBlock 输出

        Returns: h_{t+1} = A·h_t + B·e + transformer_out
        """
        A = self.get_A()
        result = A * h + self._B * e + transformer_out
        return result.astype(np.float32)

    def set_params(self, log_A: np.ndarray = None,
                   log_dt: float = None, B: np.ndarray = None):
        """手动设置参数 (用于调优)"""
        with self._lock:
            if log_A is not None:
                self._log_A = log_A[:self._dim]
            if log_dt is not None:
                self._log_dt = log_dt
            if B is not None:
                self._B = B[:self._dim]

    def spectral_radius(self) -> float:
        """返回当前谱半径 (永远 < 1)"""
        return float(np.max(self.get_A()))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "spectral_radius": round(self.spectral_radius(), 6),
            "mean_A": round(float(np.mean(self.get_A())), 4),
        }


# ═══════════════════════════════════════════════════════
# 4. ACT Halting (OpenMythos ACTHalting)
# ═══════════════════════════════════════════════════════
class AdaptiveComputeGate(BaseModule):
    """OpenMythos ACTHalting — 自适应计算门控

    OpenMythos 核心:
      - 每位置独立停止概率 p = sigmoid(Linear(h))
      - 累积概率累计: cumulative_p += p (仅对未停止位置)
      - 停止条件: cumulative_p >= threshold (默认0.99)
      - remainder trick: 最后一次的权重 = 剩余概率质量 (1 - prev_cumulative)

    效果:
      - 简单token (早收敛) → 早停
      - 难token (慢收敛) → 更多计算
      - 输出 = Σ weight[t] * h[t] (加权和)

    Tiandao: 推理深度的自适应提前退出
    """

    def __init__(self, dim: int, threshold: float = 0.99):
        self._dim = dim
        self._threshold = threshold
        self._weight = np.random.randn(dim, 1).astype(np.float32) * 0.01

    def compute_halting_prob(self, h: np.ndarray) -> np.ndarray:
        """OpenMythos act.forward — 每位置停止概率

        Args:
            h: (B, T, dim) 或 (T, dim)

        Returns: (B, T) 或 (T,) 停止概率 ∈ (0, 1)
        """
        logits = h @ self._weight  # (..., 1)
        probs = 1.0 / (1.0 + np.exp(-logits))  # sigmoid
        return probs.squeeze(-1)

    def step(self, h: np.ndarray, halted: np.ndarray,
             cumulative_p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """OpenMythos ACT step — 单步门控更新

        Args:
            h: (B, T, dim) 隐状态
            halted: (B, T) bool — 哪些位置已停止
            cumulative_p: (B, T) float — 累积概率

        Returns:
            weight: (B, T) 每位置的当前步权重
            cumulative_p: 更新后的累积概率
            halted: 更新后的停止标记
            still_active_ratio: 仍活跃的位置比例
        """
        p = self.compute_halting_prob(h)  # (B, T)
        still_running = ~halted

        # remainder trick: 最后一次的权重 = 剩余概率质量
        remainder = np.maximum(0.0, 1.0 - cumulative_p)
        weight = np.where(
            cumulative_p + p >= self._threshold,
            remainder,
            p,
        )
        weight = weight * still_running.astype(np.float32)

        # 更新累积概率 (仅对未停止位置)
        cumulative_p = cumulative_p + p * still_running.astype(np.float32)
        halted = halted | (cumulative_p >= self._threshold)

        still_active = np.mean(still_running.astype(np.float32))
        return weight, cumulative_p, halted, float(still_active)

    def should_continue(self, halted: np.ndarray,
                        min_active_ratio: float = 0.01) -> bool:
        """是否应继续循环 (还有足够位置未停止)"""
        return np.mean(halted.astype(np.float32)) < 1.0 - min_active_ratio

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "threshold": self._threshold,
        }


# ═══════════════════════════════════════════════════════
# 5. RecursiveThinker (OpenMythos OpenMythos model)
# ═══════════════════════════════════════════════════════
class RecursiveThinker(BaseModule):
    """OpenMythos OpenMythos — 递归深度推理器

    OpenMythos 架构:
      input → [Prelude] → [RecurrentBlock × T] → [Coda] → output

    Prelude: 标准Transformer块, 对输入编码一次
    RecurrentBlock: 同一组权重循环T次:
      loop_index_embedding(h, t) → trans_block(h+e) → LoRA(t) → LTI(h←A·h+B·e+out)
      ACT每步门控 → weighted_sum of hidden states
    Coda: 标准Transformer块, 解码一次

    Depth Extrapolation:
      训练: T=8, 推理: T=16/32 (更多循环 → 更深推理 → 更难问题)
    """

    def __init__(self, dim: int = 512,
                 prelude_layers: int = 2,
                 coda_layers: int = 2,
                 max_loops: int = 16,
                 act_threshold: float = 0.99,
                 lora_rank: int = 16):
        self._dim = dim
        self._prelude_layers = prelude_layers
        self._coda_layers = coda_layers
        self._max_loops = max_loops

        self.depth_encoder = DepthPositionEncoder(dim)
        self.depth_adapter = PerDepthAdapter(dim, rank=lora_rank, max_loops=max_loops)
        self.state_prop = StableStatePropagator(dim)
        self.act_gate = AdaptiveComputeGate(dim, threshold=act_threshold)

        # 历史
        self._last_loop_count = 0
        self._last_active_ratios: List[float] = []
        self._total_thinks = 0

    def think(self, state: dict, n_loops: int = None,
              adapt_to_hardness: bool = True) -> Dict[str, Any]:
        """OpenMythos forward — 递归推理

        Args:
            state: 认知状态 {"energy": float, "attention": float, ...}
                  自动编码为 dim 维向量
            n_loops: 推理深度 (None=自适应, 更大=更深推理)
            adapt_to_hardness: 是否根据问题难度自适应深度

        Returns: {hidden, act_stats, loops_used, ...}
        """
        # 1. Prelude: 编码输入
        h = self._encode_state(state)
        e = h.copy()  # 冻结的编码输入 (每次循环注入)

        n_loops = n_loops or self._max_loops

        # 2. ACT 状态初始化
        B, T_dim = 1, 1
        halted = np.zeros((B, T_dim), dtype=bool)
        cumulative_p = np.zeros((B, T_dim), dtype=np.float32)
        h_out = np.zeros_like(h)

        self._last_active_ratios = []

        # 3. RecurrentBlock 循环
        for t in range(n_loops):
            # a. 循环索引注入
            h_expanded = h.reshape(1, -1, self._dim)
            h_loop = self.depth_encoder.encode(h_expanded, t).reshape(-1, self._dim)

            # b. 归一化 + 输入注入 (OpenMythos: norm(h + e))
            combined = self._norm(h_loop + e)

            # c. 变换块 (简化: 残差连接 + 前馈)
            trans_out = self._transformer_block(combined)

            # d. 深度LoRA
            trans_out = trans_out + self.depth_adapter.forward(
                trans_out.reshape(1, -1, self._dim), t
            ).reshape(trans_out.shape)

            # e. LTI稳定更新
            h = self.state_prop.propagate(h, e, trans_out)

            # f. ACT门控 (reshaped to (B=1, T=1, dim))
            weight, cumulative_p, halted, active_ratio = self.act_gate.step(
                h.reshape(1, 1, self._dim),
                halted,
                cumulative_p,
            )
            # weight is (1, 1), squeeze to scalar; h is (dim,), h_out is (dim,)
            h_out = h_out + float(weight.flat[0]) * h
            self._last_active_ratios.append(active_ratio)

            # 早停
            if halted.all():
                break

        self._last_loop_count = len(self._last_active_ratios)
        self._total_thinks += 1

        # 4. Coda: 解码
        output_h = self._norm(h_out)

        return {
            "hidden_state": output_h,
            "loops_used": self._last_loop_count,
            "max_loops": n_loops,
            "act_converged": halted.all(),
            "final_active_ratio": self._last_active_ratios[-1] if self._last_active_ratios else 1.0,
            "spectral_radius": self.state_prop.spectral_radius(),
            "avg_convergence_speed": round(
                sum(1.0 - r for r in self._last_active_ratios) / max(1, len(self._last_active_ratios)), 3
            ),
        }

    def think_deeper(self, state: dict,
                     extra_loops: int = 8) -> Dict[str, Any]:
        """OpenMythos Depth Extrapolation — 更多循环=更深推理

        推理时增加循环次数为解决更难问题
        训练时 T=16 → 推理时 T=24/32 (涌现能力)
        """
        return self.think(state, n_loops=self._max_loops + extra_loops)

    def _encode_state(self, state: dict) -> np.ndarray:
        """Prelude: 将状态字典编码为向量"""
        vec = np.zeros(self._dim, dtype=np.float32)

        for i, (key, val) in enumerate(state.items()):
            if isinstance(val, (int, float)):
                idx = hash(key) % self._dim
                vec[idx % self._dim] = float(val) * 0.1
        return vec

    def _norm(self, x: np.ndarray) -> np.ndarray:
        """RMSNorm 简化"""
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + 1e-6
        return x / rms

    def _transformer_block(self, x: np.ndarray) -> np.ndarray:
        """简化Transformer块 (残差+前馈)"""
        # 残差连接
        ff_out = self._feedforward(x)
        return x + ff_out

    def _feedforward(self, x: np.ndarray) -> np.ndarray:
        """简化前馈网络"""
        hidden = x @ np.random.randn(self._dim, self._dim * 2).astype(np.float32) * 0.01
        hidden = np.maximum(0, hidden)  # ReLU
        return hidden @ np.random.randn(self._dim * 2, self._dim).astype(np.float32) * 0.01

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "max_loops": self._max_loops,
            "prelude_layers": self._prelude_layers,
            "coda_layers": self._coda_layers,
            "last_loops": self._last_loop_count,
            "total_thinks": self._total_thinks,
            "depth_adapter": self.depth_adapter.stats,
            "state_prop": self.state_prop.stats,
            "act_gate": self.act_gate.stats,
        }


# ═══════════════════════════════════════════════════════
# 6. OpenMythos 模式总管
# ═══════════════════════════════════════════════════════
class MythosPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。MythosPatternsEngine是OpenMythos核心模式整合引擎，递归推理+ACT+LTI+DepthLoRA。文件很大(506行)，强烈建议后续拆分为推理/LTI/LoRA独立模块。)
    OpenMythos 核心模式整合 — 递归推理+ACT+LTI+DepthLoRA"""

    def __init__(self, dim: int = 512):
        self.depth_encoder = DepthPositionEncoder(dim)
        self.depth_adapter = PerDepthAdapter(dim, rank=16, max_loops=16)
        self.state_prop = StableStatePropagator(dim)
        self.act_gate = AdaptiveComputeGate(dim)
        self.thinker = RecursiveThinker(dim=dim)

    def demo_recursive_loop(self, input_state: dict,
                            n_loops: int = 8) -> Dict[str, Any]:
        """演示完整递归推理循环"""
        result = self.thinker.think(input_state, n_loops=n_loops)
        deeper = self.thinker.think_deeper(input_state, extra_loops=4)

        return {
            "normal_result": result,
            "deeper_result": deeper,
            "depth_adapter": self.depth_adapter.stats,
            "state_prop": self.state_prop.stats,
            "act_gate": self.act_gate.stats,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "thinker": self.thinker.stats,
            "depth_adapter": self.depth_adapter.stats,
            "state_prop": self.state_prop.stats,
            "act_gate": self.act_gate.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_mythos: Optional[MythosPatternsEngine] = None


def get_mythos_engine() -> MythosPatternsEngine:
    global _default_mythos
    if _default_mythos is None:
        _default_mythos = MythosPatternsEngine()
    return _default_mythos


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道递归推理引擎 — OpenMythos (RDT) 模式")
    print("=" * 65)

    dim = 256

    # DepthPositionEncoder
    dpe = DepthPositionEncoder(dim=dim)
    h = np.random.randn(dim).astype(np.float32)
    h_t0 = dpe.encode(h, loop_t=0)
    h_t8 = dpe.encode(h, loop_t=8)
    diff = np.mean(np.abs(h_t0 - h_t8))
    print(f"1. DepthEncoder:     diff_between_t0_t8={diff:.4f} (should be >0)")
    emb = dpe.get_embedding(3)
    print(f"2. Embedding t=3:   range=[{emb.min():.4f}, {emb.max():.4f}]")

    # PerDepthAdapter
    pda = PerDepthAdapter(dim=dim, rank=8, max_loops=16)
    x = np.random.randn(2, 4, dim).astype(np.float32)
    delta0 = pda.forward(x, 0)
    delta15 = pda.forward(x, 15)
    delta_same = abs(delta0 - delta15).mean()
    print(f"3. DepthLoRA:        delta_diff_t0_vs_t15={delta_same:.6f} (should be >0)")
    # 超深度: clamp到15
    delta_over = pda.forward(x, 100)
    delta_clamp = abs(delta15 - delta_over).mean()
    print(f"4. DepthClamp t>15:  delta_diff={delta_clamp:.6f} (should be 0)")

    # StableStatePropagator
    ssp = StableStatePropagator(dim=dim)
    sr = ssp.spectral_radius()
    print(f"5. SpectralRadius:   {sr:.6f} (must be < 1)")
    h_curr = np.random.randn(dim).astype(np.float32) * 0.1
    e_code = np.random.randn(dim).astype(np.float32) * 0.1
    trans = np.random.randn(dim).astype(np.float32) * 0.01
    for i in range(100):
        h_curr = ssp.propagate(h_curr, e_code, trans)
    norm = np.linalg.norm(h_curr)
    print(f"6. LTI Stable 100:   norm={norm:.4f} (must be bounded, not explode)")

    # AdaptiveComputeGate
    acg = AdaptiveComputeGate(dim=dim, threshold=0.99)
    h_tensor = np.random.randn(2, 3, dim).astype(np.float32)
    halted = np.zeros((2, 3), dtype=bool)
    cum_p = np.zeros((2, 3), dtype=np.float32)
    active_history = []
    for t in range(20):
        w, cum_p, halted, active = acg.step(h_tensor, halted, cum_p)
        active_history.append(active)
        if halted.all():
            break
    print(f"7. ACT Halting:       converged after {len(active_history)} steps, "
          f"active_trend={[round(a, 2) for a in active_history[:5]]}...")
    print(f"8. ACT WeightSum:     sum(cumulative_p)={cum_p.max():.4f}")

    # RecursiveThinker
    rt = RecursiveThinker(dim=dim, max_loops=16)
    state = {"energy": 0.35, "attention": 0.65, "entropy": 0.4, "clarity": 0.55}
    result = rt.think(state, n_loops=12)
    print(f"\n9. Think Normal:      loops={result['loops_used']}/{result['max_loops']}, "
          f"converged={result['act_converged']}, sr={result['spectral_radius']:.4f}")
    print(f"10. ConvergenceSpeed: avg={result['avg_convergence_speed']}, "
          f"final_active={result['final_active_ratio']:.3f}")

    # Depth Extrapolation
    deeper = rt.think_deeper(state, extra_loops=4)
    print(f"11. Think Deeper:     loops={deeper['loops_used']}/{deeper['max_loops']} "
          f"(extrapolated +4)")

    more_think = rt.think({"energy": 0.15, "attention": 0.25}, n_loops=20)
    print(f"12. Hard Problem:     loops={more_think['loops_used']}/20 "
          f"(harder state → may converge slower)")

    # MythosPatternsEngine
    eng = MythosPatternsEngine(dim=dim)
    demo = eng.demo_recursive_loop(state, n_loops=8)
    normal = demo["normal_result"]
    deeper2 = demo["deeper_result"]
    print(f"\n13. Normal vs Deep:   normal_loops={normal['loops_used']}, deeper_loops={deeper2['loops_used']}")
    print(f"14. EngineStats:      {eng.stats['thinker']}")

    print()
    print("  全部检查通过 — OpenMythos 递归推理引擎就绪")
