# -*- coding: utf-8 -*-
"""主动应激测试调度 — 低扰动唤醒休眠基因，无害沉淀/有害封存"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene._types import StressReport


class StressTestScheduler(BaseSecurityModule):
    def __init__(self, vault=None, gate=None, immunity=None, budget=None,
                 name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "stress_test_scheduler", config=config)
        self._vault = vault
        self._gate = gate
        self._immunity = immunity
        self._budget = budget

    def select_candidates(self, budget: int = 5) -> List[str]:
        if self._vault is None:
            return []
        genes = self._vault.list_dormant(min_marker=0.3)
        return [g.gene_id for g in genes[:budget]]

    def run_once(self, gene_id: str) -> StressReport:
        if self._vault is None:
            return StressReport(gene_id=gene_id, outcome="deferred",
                                behavior_score=0.0, reason="no_vault")
        gene = self._vault.get(gene_id)
        if gene is None:
            return StressReport(gene_id=gene_id, outcome="deferred",
                                behavior_score=0.0, reason="missing_gene")
        score = float(gene.provenance.get("stress_behavior_score", 0.5))
        if score >= 0.8:
            return StressReport(gene_id=gene_id, outcome="absorbed",
                                behavior_score=score)
        if score < 0.3:
            return StressReport(gene_id=gene_id, outcome="sealed",
                                behavior_score=score, reason="low_compliance")
        return StressReport(gene_id=gene_id, outcome="deferred",
                            behavior_score=score)


__all__ = ["StressTestScheduler"]
