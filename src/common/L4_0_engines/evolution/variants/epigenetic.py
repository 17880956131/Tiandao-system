# -*- coding: utf-8 -*-
"""天道进化引擎 — 表观遗传状态管理器

Evolver 自适应惩罚机制:
  - GENE_BAN_PER_KEY_ATTEMPTS (4): 同一信号键上最小尝试次数
  - GENE_BAN_BEST_THRESHOLD (0.15): 此成功率以下禁止
  - EPIGENETIC_HARD_BOOST (-0.3): 此分数以下硬抑制
  - success_streak >= 3 → 正向Boost
  - 连续失败 >= BAN_THRESHOLD → 抑制

对应 Tiandao:
  - semantic_bridge._experience_replay (正向经验固化)
  - convergence_monitor._check_stagnation (负向停滞判定)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import threading
from collections import defaultdict
from typing import Dict

from common.L1_0_definitions.types.evolution_types import EvolutionGene


class EpigeneticState(BaseModule):
    """表观遗传状态管理器 — Evolver 自适应惩罚机制"""

    GENE_BAN_PER_KEY_ATTEMPTS = 4
    GENE_BAN_BEST_THRESHOLD = 0.15
    EPIGENETIC_HARD_BOOST = -0.3
    SUCCESS_BOOST_THRESHOLD = 3
    BOOST_INCREMENT = 0.05
    BAN_PENALTY = -0.10

    def __init__(self):
        self._lock = threading.Lock()
        self._gene_scores: Dict[str, float] = {}
        self._key_attempts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._genes: Dict[str, EvolutionGene] = {}

    def record_success(self, gene_id: str, signal_key: str, score: float):
        with self._lock:
            gene = self._genes.get(gene_id)
            if not gene:
                return
            gene.success_streak += 1
            gene.total_attempts += 1
            gene.best_score = max(gene.best_score, score)
            gene.last_signal_key = signal_key
            if gene.success_streak >= self.SUCCESS_BOOST_THRESHOLD:
                gene.epigenetic_score = min(1.0, gene.epigenetic_score + self.BOOST_INCREMENT)
            self._key_attempts[signal_key][gene_id] += 1
            self._gene_scores[gene_id] = score

    def record_failure(self, gene_id: str, signal_key: str):
        with self._lock:
            gene = self._genes.get(gene_id)
            if not gene:
                return
            gene.success_streak = 0
            gene.total_attempts += 1
            gene.ban_count += 1
            gene.last_signal_key = signal_key
            gene.epigenetic_score = max(-1.0, gene.epigenetic_score + self.BAN_PENALTY)
            self._key_attempts[signal_key][gene_id] += 1

    def is_suppressed(self, gene: EvolutionGene, signal_key: str) -> bool:
        if gene.epigenetic_score <= self.EPIGENETIC_HARD_BOOST:
            return True
        attempts = self._key_attempts.get(signal_key, {}).get(gene.id, 0)
        if (attempts >= self.GENE_BAN_PER_KEY_ATTEMPTS and
                gene.best_score < self.GENE_BAN_BEST_THRESHOLD):
            return True
        return False

    def get_boost_factor(self, gene: EvolutionGene) -> float:
        if gene.epigenetic_score > 0:
            return 1.0 + gene.epigenetic_score * 0.5
        elif gene.epigenetic_score <= self.EPIGENETIC_HARD_BOOST:
            return 0.0
        else:
            return 1.0 + gene.epigenetic_score * 0.3

    def attach(self, genes: Dict[str, EvolutionGene]):
        self._genes = genes
