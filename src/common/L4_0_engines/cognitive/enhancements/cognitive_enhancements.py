# -*- coding: utf-8 -*-
"""
cognitive_enhancements.py
=======================================
一组与人脑功能对齐的"认知增强模块"，用于把之前只有骨架的系统
变成有"内部思考状态"的系统:

  1. WorkingMemoryBuffer (PFC 工作记忆)
        模拟前额叶的"主动维持缓冲": 8~15 槽位，
        有衰减、有更新、有读取。
        解决: 以前的系统"一问一答，互不连贯"。

  2. GABAInhibitoryNetwork (抑制性中间神经元)
        模拟皮层 20% GABA 能神经元: 侧抑制、竞争选择、
        稀疏编码约束。防止"概念爆炸 / 激活过载"。
        解决: 之前 loss 有时会跳、Hilbert 激活一团浆糊。

  3. DualHilbertMemory (海马-新皮层分离: 语义 / 情景)
        把原先单一的 Hilbert 概念空间拆为:
          - semantic_space: 语义知识 (事实/概念)
          - episodic_space: 情景记忆 (时间/上下文/经验)
        两个空间共享量子力学形式 (叠加态 / 相干 / 熵)
        但有不同的写入规则。
        解决: 之前所有概念一锅煮，无法区分"学过的事实"
        和"刚才的对话"。

用法:
  >>> from common.L4_0_engines.cognitive.enhancements.cognitive_enhancements import (
  ...     WorkingMemoryBuffer, GABAInhibitoryNetwork, DualHilbertMemory
  ... )
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.enhancement_types import MemorySlot

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any


# =======================================================================
# 1. 工作记忆缓冲 (PFC Working Memory)
# =======================================================================


class WorkingMemoryBuffer(BaseModule):
    """
    PFC 工作记忆: 主动维持的短期记忆槽。

    - capacity:   槽位数量 (人脑中约 7±2)
    - decay_rate: 每步衰减 (模拟神经元放电逐渐停止)
    - refresh_weight: 被"读到"时的强化量

    >>> wm = WorkingMemoryBuffer(capacity=10)
    >>> wm.write("意识", strength=0.9, importance=0.8)
    >>> active = wm.read_top(k=3)
    >>> wm.step()  # 时间流逝 — 所有槽衰减
    """

    def __init__(self, capacity: int = 10, decay_rate: float = 0.07,
                 refresh_weight: float = 0.15):
        self.capacity = capacity
        self.decay_rate = decay_rate
        self.refresh_weight = refresh_weight
        self.slots: deque[MemorySlot] = deque(maxlen=capacity)
        self._t = 0

    # ------------------------------------------------------------------
    def write(self, concept: str, strength: float = 0.7,
              importance: float = 0.5) -> str:
        """写入一个概念到工作记忆。"""
        self._t += 1
        s = max(0.0, min(1.0, float(strength)))
        imp = max(0.0, min(1.0, float(importance)))

        # 1) 如果已经存在 → 刷新
        for slot in self.slots:
            if slot.concept == concept:
                slot.strength = min(1.0, slot.strength + self.refresh_weight)
                slot.importance = max(slot.importance, imp)
                slot.timestamp = self._t
                return "refresh"

        # 2) 未满 → 新建
        if len(self.slots) < self.capacity:
            self.slots.append(MemorySlot(concept, s, imp, self._t))
            return "new"

        # 3) 满了 → 覆盖最不重要 / 最老的
        victim_idx = 0
        min_score = float("inf")
        for i, slot in enumerate(self.slots):
            age_score = (self._t - slot.timestamp) * 0.03
            score = slot.strength * slot.importance - age_score
            if score < min_score:
                min_score = score
                victim_idx = i
        self.slots[victim_idx] = MemorySlot(concept, s, imp, self._t)
        return "replace"

    # ------------------------------------------------------------------
    def read_top(self, k: int = 3) -> List[Tuple[str, float]]:
        """返回当前最活跃的 k 个概念。"""
        ranked = sorted(
            self.slots,
            key=lambda s: s.strength * s.importance,
            reverse=True,
        )
        return [(s.concept, s.strength) for s in ranked[:k] if s.strength > 0.05]

    # ------------------------------------------------------------------
    def read_all(self) -> Dict[str, float]:
        return {s.concept: s.strength for s in self.slots if s.strength > 0.05}

    # ------------------------------------------------------------------
    def step(self) -> None:
        """时间流逝 — 所有槽衰减。"""
        for slot in self.slots:
            slot.strength = max(0.0, slot.strength - self.decay_rate)

    # ------------------------------------------------------------------
    def vector(self, dim: int = 64) -> np.ndarray:
        """把工作记忆压成一个特征向量 (喂给 Hilbert 或认知矩阵)。"""
        v = np.zeros(dim, dtype=np.float32)
        active = self.read_top(k=self.capacity)
        if not active:
            return v
        # 哈希式分布: 把概念名映射到 dim 中的某个位置，强度做加权
        for name, strength in active:
            idx = hash(name) % dim
            v[idx] = max(v[idx], strength)
        return v

    # ------------------------------------------------------------------
    def summary(self) -> str:
        top = self.read_top(k=5)
        names = ", ".join([f"{n}({s:.2f})" for n, s in top]) or "(空)"
        return f"工作记忆[{len(self.slots)}/{self.capacity}]: {names}"


# =======================================================================
# 2. GABA 抑制性中间神经元网络
# =======================================================================
class GABAInhibitoryNetwork(BaseModule):
    """
    模拟皮层中的 GABA 能抑制性中间神经元:
      - lateral_inhibit: 侧抑制 ("赢者通吃"的软版本)
      - sparsity_penalty: 保证稀疏编码（只有 top-k 活跃）
      - homeostasis: 全局稳态调节 (平均激活太高 → 抑制全局升高)

    >>> gaba = GABAInhibitoryNetwork(target_sparsity=0.3)
    >>> acts = np.array([0.9, 0.8, 0.2, 0.1, 0.05])
    >>> inhibited = gaba.step(acts)
    """

    def __init__(self, target_sparsity: float = 0.3,
                 inhibition_strength: float = 0.4,
                 homeo_rate: float = 0.05):
        self.target_sparsity = target_sparsity
        self.inhibition_strength = inhibition_strength
        self.homeo_rate = homeo_rate
        self._global_inhibition = 0.15   # 全局抑制基线 (动态)

    # ------------------------------------------------------------------
    def lateral_inhibit(self, acts: np.ndarray) -> np.ndarray:
        """软赢者通吃: 高激活抑制邻居, 低激活进一步被压。"""
        if acts.size == 0:
            return acts
        mean = acts.mean()
        max_a = acts.max() or 1.0
        # 每个元素被"整体平均"抑制，但最高者被抑制最少
        diff = acts - mean
        inhibited = acts - self.inhibition_strength * mean * np.tanh(diff * 2)
        # 强制稀疏: 只保留 top-k 活跃
        k = max(1, int(self.target_sparsity * acts.size))
        flat = inhibited.flatten()
        if flat.size > k:
            threshold = np.sort(flat)[-k - 1] if flat.size > k else 0.0
            flat = np.where(flat > threshold, flat, flat * 0.3)
            inhibited = flat.reshape(acts.shape)
        return np.clip(inhibited, 0.0, max_a)

    # ------------------------------------------------------------------
    def homeostasis(self, acts: np.ndarray) -> np.ndarray:
        """稳态调节: 平均激活太高 → 整体抑制。"""
        if acts.size == 0:
            return acts
        avg = acts.mean()
        delta = (avg - self.target_sparsity) * self.homeo_rate
        self._global_inhibition = max(0.0, min(0.8,
            self._global_inhibition + delta))
        return np.clip(acts - self._global_inhibition, 0.0, 1.0)

    # ------------------------------------------------------------------
    def step(self, activations: np.ndarray) -> np.ndarray:
        """一步 GABA 处理: 侧抑制 → 稳态。"""
        acts = np.asarray(activations, dtype=np.float32).flatten()
        if acts.size == 0:
            return activations
        a = self.lateral_inhibit(acts)
        a = self.homeostasis(a)
        return a

    # ------------------------------------------------------------------
    @property
    def global_inhibition_level(self) -> float:
        return self._global_inhibition


# =======================================================================
# 3. Dual Hilbert Memory: 语义 + 情景 双空间
# =======================================================================
@dataclass
class EpisodicEntry:
    """一个情景记忆片段"""
    concepts: Dict[str, float]          # 这一情景涉及的概念和强度
    context: str = ""                    # 文字化的上下文描述
    timestamp: int = 0                   # 时间戳
    coherence: float = 0.0               # 当时的相干性快照
    _vector: Optional[np.ndarray] = None  # 缓存的 64D 向量

    def vector(self, dim: int = 64) -> np.ndarray:
        """把情景编码为一个向量（供 Hilbert 写入）。"""
        if self._vector is not None and self._vector.size == dim:
            return self._vector
        v = np.zeros(dim, dtype=np.float32)
        for name, strength in self.concepts.items():
            idx = hash(name) % dim
            v[idx] = max(v[idx], float(strength))
        self._vector = v
        return v


class DualHilbertMemory(BaseModule):
    """
    双空间记忆:
      semantic_space: 语义知识 (长期、稳定、缓慢更新)
      episodic_space: 情景记忆 (短期、动态、快速写入)

    两个空间都是简单的 Dict[str → float] + 相干/熵统计，
    结构等价于原来的 Hilbert，但写入规则不同:
      - 语义: 累加慢，衰减更慢
      - 情景: 追加快，衰减快（像做梦一样"飘走"）

    >>> dh = DualHilbertMemory()
    >>> dh.write_semantic({"意识": 0.8, "认知": 0.6})
    >>> dh.write_episodic({"刚才用户问": 0.9, "四头注意力": 0.7})
    >>> merged = dh.integrate(alpha=0.7)  # alpha=语义权重
    """

    def __init__(self, semantic_decay: float = 0.01,
                 episodic_decay: float = 0.15,
                 max_episodes: int = 50):
        self.semantic_space: Dict[str, float] = {}
        self.episodic_space: Dict[str, float] = {}
        self.episodic_log: deque[EpisodicEntry] = deque(maxlen=max_episodes)
        self.semantic_decay = semantic_decay
        self.episodic_decay = episodic_decay
        self._t = 0
        self._working_memory: Optional[Any] = None

    # ------------------------------------------------------------------
    def write_semantic(self, concepts: Dict[str, float]) -> None:
        """写入语义空间 — 累加慢。"""
        for k, v in concepts.items():
            if not k:
                continue
            self.semantic_space[k] = (
                self.semantic_space.get(k, 0.0) + 0.15 * float(v)
            )
        self._normalize(self.semantic_space)

    # ------------------------------------------------------------------
    def write_episodic(self, concepts: Dict[str, float],
                       context: str = "") -> None:
        """写入情景空间 — 快速、会快速衰退。"""
        self._t += 1
        for k, v in concepts.items():
            if not k:
                continue
            self.episodic_space[k] = (
                self.episodic_space.get(k, 0.0) + 0.4 * float(v)
            )
        self._normalize(self.episodic_space)
        # 记录 episode 片段
        coh = float(np.std(list(self.episodic_space.values())) or 0.0)
        self.episodic_log.append(
            EpisodicEntry(concepts=dict(concepts),
                          context=context,
                          timestamp=self._t,
                          coherence=coh)
        )

    # ------------------------------------------------------------------
    def integrate(self, alpha: float = 0.6) -> Dict[str, float]:
        """
        把语义 + 情景 合成为一个概念概率分布。
        alpha 是语义权重 (0..1):
          alpha=1.0 → 完全相信"学过的知识"
          alpha=0.0 → 只相信"刚才的经历"
          alpha=0.6 → 默认: 知识为主，经验为辅
        """
        merged: Dict[str, float] = {}
        for k, v in self.semantic_space.items():
            merged[k] = merged.get(k, 0.0) + alpha * v
        for k, v in self.episodic_space.items():
            merged[k] = merged.get(k, 0.0) + (1.0 - alpha) * v
        self._normalize(merged)
        return merged

    # ------------------------------------------------------------------
    def decay(self) -> None:
        """时间流逝: 语义慢衰减，情景快衰减。"""
        for k in list(self.semantic_space.keys()):
            self.semantic_space[k] *= (1.0 - self.semantic_decay)
            if self.semantic_space[k] < 0.01:
                del self.semantic_space[k]
        for k in list(self.episodic_space.keys()):
            self.episodic_space[k] *= (1.0 - self.episodic_decay)
            if self.episodic_space[k] < 0.01:
                del self.episodic_space[k]

    # ------------------------------------------------------------------
    @property
    def n_semantic(self) -> int:
        return len(self.semantic_space)

    @property
    def n_episodic(self) -> int:
        return len(self.episodic_space)

    # ------------------------------------------------------------------
    def bind_working_memory(self, working_memory: Any) -> None:
        """[P444修复] 绑定工作记忆对象到双空间记忆。

        保存工作记忆引用，供情景侧（episodic_space/episodic_log）联动访问；
        与 axis.py 的 bind_* 风格一致：仅引用保存 + None 防御。
        """
        if working_memory is None:
            return
        self._working_memory = working_memory

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(d: Dict[str, float]) -> None:
        if not d:
            return
        s = sum(d.values())
        if s <= 0:
            return
        for k in d:
            d[k] = d[k] / s

    # ------------------------------------------------------------------
    def summary(self) -> str:
        top_sem = sorted(self.semantic_space.items(),
                         key=lambda x: -x[1])[:5]
        top_epi = sorted(self.episodic_space.items(),
                         key=lambda x: -x[1])[:5]
        sem_str = ", ".join([f"{k}({v:.2f})" for k, v in top_sem]) or "(空)"
        epi_str = ", ".join([f"{k}({v:.2f})" for k, v in top_epi]) or "(空)"
        return (f"语义空间[{self.n_semantic}]: {sem_str}\n"
                f"  情景空间[{self.n_episodic}]: {epi_str}\n"
                f"  情景片段数: {len(self.episodic_log)}")
