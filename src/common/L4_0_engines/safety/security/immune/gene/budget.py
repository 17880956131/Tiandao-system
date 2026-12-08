# -*- coding: utf-8 -*-
"""突变预算 — 限制单轮唤醒/进化的突变总量，防参数爆炸/权重坍塌

对齐 FreeToken cache_budget: 支持按基因预留(reserve)/回收(reclaim)/按优先级再平衡(rebalance)。
"""
from __future__ import annotations

from typing import Any, Dict

from common.L3_0_base.base.security.module import BaseSecurityModule


class MutationBudget(BaseSecurityModule):
    def __init__(self, total: float = 100.0, name: str = None,
                 config: Dict[str, Any] = None):
        super().__init__(name=name or "mutation_budget", config=config)
        self._total = float(total)
        self._used = 0.0
        self._reserved = 0.0
        self._per_gene: Dict[str, float] = {}
        self._reservations: Dict[str, float] = {}

    def consume(self, gene_id: str, mutation: dict) -> bool:
        cost = float(mutation.get("mutation_cost", mutation.get("delta", 0.0)))
        if self._used + cost > self._total - self._reserved:
            return False
        self._used += cost
        self._per_gene[gene_id] = self._per_gene.get(gene_id, 0.0) + cost
        return True

    def reserve(self, gene_id: str, amount: float) -> bool:
        amount = float(amount)
        if amount <= 0 or self._used + self._reserved + amount > self._total:
            return False
        self._reserved += amount
        self._reservations[gene_id] = self._reservations.get(gene_id, 0.0) + amount
        return True

    def release_reservation(self, gene_id: str) -> float:
        amount = self._reservations.pop(gene_id, 0.0)
        if amount:
            self._reserved = max(0.0, self._reserved - amount)
        return amount

    def reclaim(self, gene_id: str, amount: float = None) -> float:
        """回收该基因已消耗的预算。amount 缺省为全部回收，且不超过实际消耗。"""
        used = self._per_gene.get(gene_id, 0.0)
        if amount is None:
            amount = used
        amount = min(float(amount), used)
        if amount > 0:
            remaining = used - amount
            if remaining <= 0:
                self._per_gene.pop(gene_id, None)
            else:
                self._per_gene[gene_id] = remaining
            self._used = max(0.0, self._used - amount)
        return amount

    def rebalance(self, priority_map: Dict[str, float] = None,
                  keep_priority_threshold: float = 0.0) -> dict:
        """按优先级回收低优先级基因的预留，为高优先级腾出可用预算。"""
        reclaimed: Dict[str, float] = {}
        if priority_map is not None:
            for gene_id in list(self._reservations.keys()):
                priority = priority_map.get(gene_id, float("-inf"))
                if priority < keep_priority_threshold:
                    amount = self.release_reservation(gene_id)
                    if amount > 0:
                        reclaimed[gene_id] = amount
        return {
            "rebalanced": bool(reclaimed),
            "reclaimed": reclaimed,
            "available": self.available(),
        }

    def available(self) -> float:
        return max(0.0, self._total - self._used - self._reserved)

    def reserved(self) -> float:
        return self._reserved

    def per_gene_usage(self) -> Dict[str, float]:
        return {k: round(v, 6) for k, v in self._per_gene.items()}

    def total_remaining(self) -> float:
        return self._total - self._used

    def top_up(self, amount: float) -> None:
        self._total += float(amount)


__all__ = ["MutationBudget"]
