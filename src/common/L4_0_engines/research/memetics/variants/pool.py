# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import threading
import numpy as np
from collections import defaultdict
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.meme_types import Meme, MemeScope
from common.L4_0_engines.evolution.engine import MutationCategory


class MemePool(BaseModule):
    DORMANT_TTL_MS = 3600000
    CLEANUP_MAX_AGE_MS = 86400000
    MAX_MEMES_PER_NICHE = 8
    MIN_NICHE_DIVERSITY = 2

    def __init__(self, max_total_memes: int = 100):
        self._memes: Dict[str, Meme] = {}
        self._by_niche: Dict[str, List[str]] = defaultdict(list)
        self._by_scope: Dict[str, List[str]] = defaultdict(list)
        self._by_category: Dict[str, List[str]] = defaultdict(list)
        self._max_total = max_total_memes
        self._lock = threading.Lock()
        self._generation_counter = 0

    def add(self, meme: Meme):
        with self._lock:
            self._memes[meme.id] = meme
            self._by_niche[meme.niche].append(meme.id)
            self._by_scope[meme.scope.value].append(meme.id)
            self._by_category[meme.category.value].append(meme.id)
            self._generation_counter += 1

    def remove(self, meme_id: str):
        with self._lock:
            meme = self._memes.pop(meme_id, None)
            if meme:
                self._by_niche[meme.niche].remove(meme_id)
                self._by_scope[meme.scope.value].remove(meme_id)
                self._by_category[meme.category.value].remove(meme_id)

    def get(self, meme_id: str) -> Optional[Meme]:
        return self._memes.get(meme_id)

    def get_by_niche(self, niche: str) -> List[Meme]:
        return [self._memes[mid] for mid in self._by_niche.get(niche, []) if mid in self._memes]

    def get_by_scope(self, scope: MemeScope) -> List[Meme]:
        return [self._memes[mid] for mid in self._by_scope.get(scope.value, []) if mid in self._memes]

    def get_by_category(self, category: MutationCategory) -> List[Meme]:
        return [self._memes[mid] for mid in self._by_category.get(category.value, []) if mid in self._memes]

    def niche_competition(self, niche: str) -> List[Meme]:
        memes = self.get_by_niche(niche)
        if not memes:
            return []

        for m in memes:
            m.competitive_rank = m.best_score * 0.7 + m.infection_rate() * 0.3

        memes.sort(key=lambda m: m.competitive_rank, reverse=True)

        capacity = min(
            memes[0].carrying_capacity if memes else self.MAX_MEMES_PER_NICHE,
            self.MAX_MEMES_PER_NICHE
        )

        eliminated = []
        for m in memes[capacity:]:
            if not m.is_solidified:
                m.dormant_since = time.time()
                eliminated.append(m)

        return eliminated

    def cleanup_dormant(self) -> List[str]:
        removed = []
        now = time.time()
        for mid, meme in list(self._memes.items()):
            if meme.is_dormant(self.DORMANT_TTL_MS):
                if (now - meme.dormant_since) * 1000 > self.CLEANUP_MAX_AGE_MS:
                    self.remove(mid)
                    removed.append(mid)
        return removed

    def diversity_index(self) -> float:
        total = len(self._memes)
        if total == 0:
            return 0.0
        proportions = []
        for niche in self._by_niche:
            p = len(self._by_niche[niche]) / total
            if p > 0:
                proportions.append(p)
        return -sum(p * np.log(p) for p in proportions) if proportions else 0.0

    def age_distribution(self) -> Dict[str, int]:
        dist = {"newborn": 0, "young": 0, "mature": 0, "old": 0}
        for m in self._memes.values():
            cycles = m.age_cycles
            if cycles < 5: dist["newborn"] += 1
            elif cycles < 15: dist["young"] += 1
            elif cycles < 30: dist["mature"] += 1
            else: dist["old"] += 1
        return dist

    @property
    def size(self) -> int:
        return len(self._memes)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_memes": self.size,
            "niches": len(self._by_niche),
            "diversity_index": round(self.diversity_index(), 3),
            "generation": self._generation_counter,
            "by_niche": {k: len(v) for k, v in self._by_niche.items()},
            "by_scope": {k: len(v) for k, v in self._by_scope.items()},
            "by_category": {k: len(v) for k, v in self._by_category.items()},
            "age_distribution": self.age_distribution(),
            "solidified_count": sum(1 for m in self._memes.values() if m.is_solidified),
            "dormant_count": sum(1 for m in self._memes.values() if m.dormant_since > 0),
        }
