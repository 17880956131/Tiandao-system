# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Set

from common.L1_0_definitions.types.meme_types import Meme, MemeScope
import importlib
_pool_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.pool")
MemePool = getattr(_pool_mod, "MemePool")


class MemeSolidifier(BaseModule):
    MIN_PUBLISH_SCORE = 0.78
    BROADCAST_SCORE = 0.7
    MAX_RETRIES = 2
    VALIDATION_TIMEOUT_S = 180
    SELF_PR_MIN_SCORE = 0.85
    SELF_PR_MIN_STREAK = 3
    SELF_PR_COOLDOWN_S = 86400

    def __init__(self, pool: MemePool):
        self.pool = pool
        self._solidified_count = 0
        self._broadcast_queue: deque = deque(maxlen=20)
        self._published_hashes: Set[str] = set()

    def verify(self, meme: Meme, fitness: float) -> bool:
        if meme.is_solidified:
            return True
        if fitness < self.MIN_PUBLISH_SCORE:
            return False
        if meme.success_streak < self.SELF_PR_MIN_STREAK:
            return False
        if meme.best_score < self.MIN_PUBLISH_SCORE:
            return False
        return True

    def solidify(self, meme: Meme) -> bool:
        meme.is_solidified = True
        meme.solidified_at = time.time()
        meme.publish_score = meme.best_score
        self._solidified_count += 1

        content = f"{meme.name}:{'.'.join(meme.strategy_steps)}:{meme.niche}"
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        meme.dormant_since = 0

        self._published_hashes.add(content_hash)
        return True

    def broadcast(self, meme: Meme, target_niches: List[str] = None) -> int:
        if meme.publish_score < self.BROADCAST_SCORE:
            return 0

        broadcast_count = 0
        for niche in (target_niches or [meme.niche]):
            if niche != meme.niche:
                broadcast_meme = Meme(
                    id=f"broadcast_{uuid.uuid4().hex[:10]}",
                    name=f"[BROADCAST] {meme.name}",
                    category=meme.category,
                    scope=MemeScope.GLOBAL,
                    niche=niche,
                    parent_meme_id=meme.id,
                    signals_match=list(meme.signals_match),
                    strategy_steps=list(meme.strategy_steps),
                    replication_fidelity=meme.replication_fidelity * 0.9,
                    virulence=meme.virulence * 0.7,
                )
                self.pool.add(broadcast_meme)
                broadcast_count += 1

        return broadcast_count

    def is_duplicate(self, meme: Meme) -> bool:
        content = f"{meme.name}:{'.'.join(meme.strategy_steps)}:{meme.niche}"
        return hashlib.sha256(content.encode()).hexdigest()[:16] in self._published_hashes

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "solidified_count": self._solidified_count,
            "broadcast_queue": len(self._broadcast_queue),
            "published_hashes": len(self._published_hashes),
        }
