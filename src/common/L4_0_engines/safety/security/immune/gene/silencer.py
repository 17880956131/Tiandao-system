# -*- coding: utf-8 -*-
"""表观静默器 — 随闲置时间加深静默标记，抑制伪唤醒"""
from __future__ import annotations

import time
from typing import Any, Dict

from common.L3_0_base.base.security.module import BaseSecurityModule


class EpigeneticSilencer(BaseSecurityModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "epigenetic_silencer", config=config)
        self._markers: Dict[str, float] = {}
        self._deepen_per_second = 0.005
        self._threshold = 0.8

    def tick(self) -> None:
        now = time.time()
        for gid, marker in list(self._markers.items()):
            self._markers[gid] = min(1.0, marker + self._deepen_per_second)

    def deepen(self, gene_id: str, inactive_seconds: float) -> None:
        cur = self._markers.get(gene_id, 0.0)
        self._markers[gene_id] = min(
            1.0, cur + inactive_seconds * self._deepen_per_second)

    def is_suppressed(self, gene_id: str, threshold: float = 0.8) -> bool:
        return self._markers.get(gene_id, 0.0) >= threshold

    def demethylate(self, gene_id: str) -> None:
        self._markers[gene_id] = 0.0

    def get_marker(self, gene_id: str) -> float:
        return self._markers.get(gene_id, 0.0)

    def set_threshold(self, threshold: float) -> None:
        self._threshold = threshold


__all__ = ["EpigeneticSilencer"]
