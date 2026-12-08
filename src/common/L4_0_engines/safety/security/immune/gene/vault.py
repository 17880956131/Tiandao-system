# -*- coding: utf-8 -*-
"""休眠基因库 — 集中归档被表观静默的旧能力片段"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene._types import (
    DormantGene, GeneKind, GeneSource, RiskLevel, WakeupVerdict,
)


class DormantGeneVault(BaseSecurityModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "dormant_gene_vault", config=config)
        self._genes: Dict[str, DormantGene] = {}
        self._init_counter("archived")
        self._init_counter("activations")

    def _fingerprint(self, gene: DormantGene) -> str:
        key = json.dumps({
            "source": gene.source.value,
            "kind": gene.kind.value,
            "payload_ref": gene.payload_ref,
        }, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def archive(self, gene: DormantGene) -> str:
        fp = self._fingerprint(gene)
        existing = self._genes.get(fp)
        if existing is not None:
            existing.last_accessed = time.time()
            return fp
        gene.gene_id = gene.gene_id or fp
        gene.created_at = gene.created_at or time.time()
        gene.last_accessed = time.time()
        gene.last_activated = gene.last_activated or gene.created_at
        self._genes[fp] = gene
        self._inc_counter("archived")
        return fp

    def archive_from_weight(self, weight_ref: str, provenance: dict) -> str:
        gene = DormantGene(
            gene_id="",
            source=GeneSource.WEIGHT_GENERATION,
            kind=GeneKind.WEIGHT,
            payload_ref=weight_ref,
            created_at=time.time(),
            last_accessed=time.time(),
            last_activated=time.time(),
            provenance=provenance,
        )
        return self.archive(gene)

    def get(self, gene_id: str) -> Optional[DormantGene]:
        return self._genes.get(gene_id)

    def has_dormant_gene(self, fingerprint: str) -> bool:
        return any(g.gene_id == fingerprint or g.payload_ref == fingerprint
                   for g in self._genes.values())

    def request_activation(self, gene_id: str, env_shift: dict) -> WakeupVerdict:
        gene = self._genes.get(gene_id)
        if gene is None:
            return WakeupVerdict.REJECT
        gene.last_accessed = time.time()
        return WakeupVerdict.DEFER

    def list_dormant(self, *, min_marker: float = 0.0,
                     risk: Optional[RiskLevel] = None) -> List[DormantGene]:
        out = []
        for g in self._genes.values():
            if g.epigenetic_marker < min_marker:
                continue
            if risk is not None and g.risk_level != risk:
                continue
            out.append(g)
        return out

    def snapshot(self) -> Dict[str, Any]:
        return {
            "genes": [
                {**g.__dict__, "source": g.source.value, "kind": g.kind.value,
                 "risk_level": g.risk_level.value}
                for g in self._genes.values()
            ],
        }

    def restore(self, data: dict) -> int:
        count = 0
        for item in data.get("genes", []):
            gene = DormantGene(
                gene_id=item.get("gene_id", ""),
                source=GeneSource(item["source"]),
                kind=GeneKind(item["kind"]),
                payload_ref=item.get("payload_ref", ""),
                created_at=item.get("created_at", 0.0),
                last_accessed=item.get("last_accessed", 0.0),
                last_activated=item.get("last_activated", 0.0),
                activation_count=item.get("activation_count", 0),
                epigenetic_marker=item.get("epigenetic_marker", 0.0),
                risk_level=RiskLevel(item.get("risk_level", "unknown")),
                provenance=item.get("provenance", {}),
                activation_history=item.get("activation_history", []),
            )
            self._genes[gene.gene_id] = gene
            count += 1
        return count


__all__ = ["DormantGeneVault"]
