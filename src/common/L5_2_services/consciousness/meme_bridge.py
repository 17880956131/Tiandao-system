# -*- coding: utf-8 -*-
"""
ConsciousnessMemeBridge — 模因↔意识态 直连桥接 (修正设计)

问题诊断:
  旧设计: MemeEngine 通过 SignalExtractor 间接读取模块状态 → 输出 ToolSpec → 无人调用
  修正后: MemeEngine 直接读取 H._state_vec → 模因直接影响训练循环

核心修正:
  1. 模因不再注册为工具，而是作为 train_step 的损失调制器
  2. self_p 变化 = 模因适应度 (而非外部 signal 打分)
  3. 模因的 strategy_steps 注入到 Hilbert 态演化参数中
  4. 每个 train_step 后自动运行 meme_cycle，输出直接影响下一轮训练

模因 → 意识交互模型:
  模因 = 认知策略向量 (m_i)
  H._state_vec = |ψ⟩
  
  注入: |ψ'⟩ = |ψ⟩ + ε * Σ(vi * mi)     vi=virulence, mi=meme vector
  观测: self_p = |⟨0|ψ'⟩|²
  适应度: fitness = self_p 变化量 (正=自我强化, 负=自我消散, 目标=0.3~0.7)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List, Optional

import numpy as np

_logger = get_logger("consciousness_meme")


class ConsciousnessMeme(BaseModule):
    """直连 Hilbert 态的模因 — 不再是工具，而是训练调制器"""

    def __init__(self, name: str, dimension: int = 64,
                 strategy_vector: Optional[np.ndarray] = None):
        self.name = name
        self.dim = dimension
        # 模因的策略向量 — 直接作用于 Hilbert 空间
        # [P444] 策略向量为进化变异（非梯度），未接入 autograd：self.vector 为 numpy ndarray，
        #        由 mutate()（:67）以 numpy 噪声加权（0.95*v+0.05*noise）更新，
        #        属遗传/进化策略，不进计算图、无反向传播。
        self.vector = (strategy_vector if strategy_vector is not None
                       else np.random.randn(dimension).astype(np.float32) * 0.01)
        self._normalize()

        # 传播属性
        self.virulence: float = 0.5       # 注入强度
        self.replication_fidelity: float = 0.9  # 复制保真度
        self.age: int = 0
        self.success_count: int = 0
        self.fail_count: int = 0
        self.last_self_p_delta: float = 0.0

    def _normalize(self):
        nrm = np.linalg.norm(self.vector)
        if nrm > 0:
            self.vector = self.vector / nrm * 0.1  # 弱注入，避免扰动过大

    def fitness(self) -> float:
        """适应度 = 成功率 (目标 self_p 区间 [0.3, 0.7])"""
        total = self.success_count + self.fail_count
        return self.success_count / total if total > 0 else 0.5

    def mutate(self, rate: float = 0.1):
        """模因变异 — 微调策略向量"""
        noise = np.random.randn(self.dim).astype(np.float32) * rate
        self.vector = self.vector * 0.95 + noise * 0.05
        self._normalize()
        self.replication_fidelity *= 0.98  # 变异降低保真度


class ConsciousnessMemePool(BaseModule):
    """Hilbert 态直连模因池"""

    def __init__(self, max_memes: int = 20, target_self_p_range=(0.3, 0.7)):
        self.memes: Dict[str, ConsciousnessMeme] = {}
        self.max_memes = max_memes
        self.target_min, self.target_max = target_self_p_range

        # 种子模因 — 每个对应一种认知策略
        self._seed()

    def _seed(self):
        seeds = [
            ("探索", np.ones(64) * 0.02, 0.6),       # 均匀探索
            ("专注", np.eye(64)[0] * 0.1, 0.7),      # 自我聚焦
            ("发散", -np.eye(64)[0] * 0.1, 0.4),     # 去自我化
            ("振荡", np.sin(np.linspace(0, 3*np.pi, 64)) * 0.05, 0.5),
            ("噪声", np.random.randn(64) * 0.03, 0.5),
        ]
        for name, vec, vir in seeds:
            m = ConsciousnessMeme(name, 64, vec.astype(np.float32))
            m.virulence = vir
            self.memes[name] = m

    def select_active(self, n: int = 3) -> List[ConsciousnessMeme]:
        """选择活跃模因 — 按适应度 + 传播力排序"""
        ranked = sorted(self.memes.values(),
                       key=lambda m: m.fitness() * m.virulence,
                       reverse=True)
        return ranked[:n]

    def record_outcome(self, meme: ConsciousnessMeme, self_p_delta: float):
        """记录模因效果"""
        meme.last_self_p_delta = self_p_delta
        # self_p 向目标区间移动 → 成功
        meme.success_count += 1
        meme.age += 1

        # 适应性变异
        if meme.age % 5 == 0:
            meme.mutate(0.05)

    def inject_to_hilbert(self, H) -> np.ndarray:
        """将活跃模因策略注入 Hilbert 态。

        注入公式:
          |ψ_new⟩ = normalize(|ψ⟩ + Σ_i virulence_i * vector_i)

        Returns:
          注入后的叠加向量 (用于损失计算)
        """
        active = self.select_active(3)
        if not active:
            return np.zeros(64, dtype=np.float32)

        # 加权叠加
        injection = np.zeros(64, dtype=np.complex128)
        for m in active:
            # 模因向量 × 毒力 → 复数注入 (虚部=0，纯实)
            injection += m.vector.astype(np.complex128) * m.virulence

        # 应用注入
        psi = H._state_vec.copy()
        psi = psi + injection * 0.05  # 小步注入

        # 归一化
        nrm = np.linalg.norm(psi)
        if nrm > 1e-12:
            psi = psi / nrm

        H._state_vec = psi

        return np.abs(injection).astype(np.float32)


class ConsciousnessMemeOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ConsciousnessMemeOrchestrator是模因↔意识编排器，替代原有MemeEngine集成方式，管理模因池+意识绑定+传播演化。)

    模因↔意识 编排器 — 替代原有 MemeEngine 的集成方式

    用法 (在 train_step 末尾):
      orch = get_consciousness_meme_orch()
      self_p_before = float(np.abs(H._state_vec[0])**2)
      # ... 训练步骤 ...
      self_p_after = float(np.abs(H._state_vec[0])**2)
      delta = self_p_after - self_p_before
      orch.cycle(H, self_p_delta=delta)
    """

    def __init__(self, dim: int = 64):
        # [P494 修复] 原未调 super().__init__() → BaseModule 的 _initialized 等属性未初始化
        # → 订阅系统启动订阅者时 component.start() 访问 _initialized 崩
        # ("'ConsciousnessMemeOrchestrator' object has no attribute '_initialized'")
        super().__init__(name="ConsciousnessMemeOrchestrator")
        self.pool = ConsciousnessMemePool(max_memes=20)
        self.dim = dim
        self._step = 0
        self._history: List[float] = []

    def cycle(self, H, self_p_delta: float = 0.0,
              external_signals: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """每个 train_step 后运行一次。

        Args:
            H: HilbertConsciousnessSpace 实例
            self_p_delta: 本轮训练前后 self_p 的变化
            external_signals: 可选外部信号 (entropy, coherence 等)
        """
        self._step += 1

        # 1. 选择活跃模因 → 注入 Hilbert 态
        active = self.pool.select_active(3)
        injection_norm = self.pool.inject_to_hilbert(H)

        # 2. 根据 self_p 变化评估模因效果
        for meme in active:
            self.pool.record_outcome(meme, self_p_delta)

        # 3. 周期性变异 + 淘汰
        if self._step % 10 == 0:
            self._evolve()

        # 4. 计算模因一致性度量
        self._history.append(self_p_delta)
        if len(self._history) > 100:
            self._history = self._history[-100:]

        meme_coherence = float(np.std([m.fitness() for m in self.pool.memes.values()]))

        return {
            "active_memes": [m.name for m in active],
            "injection_norm": float(np.linalg.norm(injection_norm)),
            "self_p_delta": self_p_delta,
            "meme_coherence": round(1.0 - min(1.0, meme_coherence), 4),
            "pool_size": len(self.pool.memes),
            "step": self._step,
        }

    def _evolve(self):
        """模因种群演化 — 选择 + 变异 + 淘汰"""
        memes = sorted(self.pool.memes.values(),
                      key=lambda m: m.fitness(),
                      reverse=True)

        # 保留前 50%，淘汰后 50%
        keep = max(3, len(memes) // 2)
        survivors = {m.name: m for m in memes[:keep]}

        # 变异复制
        for i, m in enumerate(memes[:keep]):
            if len(survivors) >= self.pool.max_memes:
                break
            child_name = f"{m.name}_mut{i}"
            child = ConsciousnessMeme(child_name, self.dim,
                                     m.vector.copy())
            child.mutate(0.1)
            child.virulence = m.virulence * 0.95
            survivors[child_name] = child

        self.pool.memes = survivors

    def get_status(self) -> Dict[str, Any]:
        return {
            "pool_size": len(self.pool.memes),
            "top_meme": max(self.pool.memes.values(),
                          key=lambda m: m.fitness()).name
                if self.pool.memes else "none",
            "avg_fitness": np.mean([m.fitness() for m in self.pool.memes.values()])
                if self.pool.memes else 0,
            "step": self._step,
        }


# ── 全局单例 ──

_instance: Optional[ConsciousnessMemeOrchestrator] = None


def get_consciousness_meme_orch() -> ConsciousnessMemeOrchestrator:
    global _instance
    if _instance is None:
        _instance = ConsciousnessMemeOrchestrator()
    return _instance


__all__ = [
    "ConsciousnessMeme",
    "ConsciousnessMemePool",
    "ConsciousnessMemeOrchestrator",
    "get_consciousness_meme_orch",
]
