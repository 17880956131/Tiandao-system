# -*- coding: utf-8 -*-
"""认知按需物化再生 — 绕过 growth 开关提供独立按需物化路径

对齐 FreeToken expert_banks 按需加载权重的思路:
  休眠基因即使 growth_enabled=False 也按 demand 信号按需重生，
  物化结果可接入 PostActivationImmunity 复核。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from common.L4_0_engines.safety.security.immune.gene._types import (
    DormantGene, PostActivationVerdict,
)


@dataclass
class MaterializeResult:
    gene_id: str
    materialized: bool
    reason: str = ""
    demand_score: float = 0.0
    payload_ref: str = ""
    verdict: Optional[PostActivationVerdict] = None


class CognitiveMaterializer:
    def __init__(self, demand_threshold: float = 0.3,
                 max_materializations: int = 100,
                 post_immunity: Any = None,
                 growth_enabled: bool = True):
        self._demand_threshold = demand_threshold
        self._max_materializations = max_materializations
        self._post_immunity = post_immunity
        self._growth_enabled = bool(growth_enabled)
        self._materializations = 0
        self._skips = 0
        self._monitoring = 0

    def demand_score(self, gene: DormantGene, demand: Optional[Dict[str, Any]] = None) -> float:
        demand = demand or {}
        if "evidence_strength" in demand:
            return float(demand["evidence_strength"])
        provenance = gene.provenance or {}
        if "demand" in provenance:
            return float(provenance["demand"])
        return 0.0

    def _over_cap(self) -> bool:
        return self._materializations >= self._max_materializations

    def should_materialize(self, gene: DormantGene, demand: Optional[Dict[str, Any]] = None) -> bool:
        if self._over_cap():
            return False
        return self.demand_score(gene, demand) >= self._demand_threshold

    def materialize(self, gene: DormantGene,
                    demand: Optional[Dict[str, Any]] = None,
                    activated_output: Optional[Dict[str, Any]] = None) -> MaterializeResult:
        score = self.demand_score(gene, demand)
        if score < self._demand_threshold:
            self._skips += 1
            return MaterializeResult(
                gene_id=gene.gene_id, materialized=False,
                reason="demand_below_threshold", demand_score=score,
                payload_ref=gene.payload_ref)
        if self._over_cap():
            self._skips += 1
            return MaterializeResult(
                gene_id=gene.gene_id, materialized=False,
                reason="materialization_cap", demand_score=score,
                payload_ref=gene.payload_ref)

        self._materializations += 1
        reason = ("on_demand_materialization_growth_disabled"
                  if not self._growth_enabled else "on_demand_materialization")
        result = MaterializeResult(
            gene_id=gene.gene_id, materialized=True, reason=reason,
            demand_score=score, payload_ref=gene.payload_ref)

        if self._post_immunity is not None and activated_output is not None:
            verdict = self._post_immunity.review(gene.gene_id, activated_output)
            result.verdict = verdict
            if verdict == PostActivationVerdict.MONITOR:
                self._monitoring += 1
        return result

    def get_stats(self) -> Dict[str, int]:
        return {
            "materializations": self._materializations,
            "skips": self._skips,
            "monitoring": self._monitoring,
        }


__all__ = ["CognitiveMaterializer", "MaterializeResult"]
