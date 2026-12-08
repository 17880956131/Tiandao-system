# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import threading
import uuid
import random
from collections import deque
from typing import Any, Dict, List

from common.L1_0_definitions.types.meme_types import Meme, MemeScope
import importlib
_pool_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.pool")
MemePool = getattr(_pool_mod, "MemePool")
_suppression_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.suppression")
MemeSuppression = getattr(_suppression_mod, "MemeSuppression")
_drift_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.drift")
MemeDrift = getattr(_drift_mod, "MemeDrift")


class MemePropagator(BaseModule):
    OUTBOUND_INTERVAL_S = 5.0
    IDLE_THRESHOLD_S = 300.0

    def __init__(self, pool: MemePool, suppression: MemeSuppression,
                 drift: MemeDrift):
        self.pool = pool
        self.suppression = suppression
        self.drift = drift
        self._mailbox_in: deque = deque(maxlen=50)
        self._mailbox_out: deque = deque(maxlen=50)
        self._last_active_at = time.time()
        self._propagation_count = 0
        self._lock = threading.Lock()

    def propagate(self, meme: Meme, target_scopes: List[MemeScope],
                  mutation_rate: float = 0.0,
                  force: bool = False) -> int:
        infections = 0
        meme.propagation_count += 1

        for scope in target_scopes:
            if not force and random.random() > meme.infection_rate():
                continue

            child = meme.replicate(mutation_rate)

            env = f"propagation:{scope.value}"
            if self.suppression.is_suppressed(child, env):
                continue

            self.pool.add(child)
            meme.successful_infections += 1
            infections += 1

            self._mailbox_out.append({
                "type": "meme_propagate",
                "meme_id": child.id,
                "parent_id": meme.id,
                "target_scope": scope.value,
                "generation": child.copy_generation,
                "time": time.time(),
            })

        self._propagation_count += 1
        return infections

    def receive(self, meme: Meme, source_module: str = "external") -> bool:
        with self._lock:
            self._mailbox_in.append({
                "type": "meme_arrival",
                "meme_id": meme.id,
                "source": source_module,
                "niche": meme.niche,
                "time": time.time(),
            })

            self.pool.add(meme)
            self._last_active_at = time.time()
            return True

    @property
    def is_idle(self) -> bool:
        return (time.time() - self._last_active_at) >= self.IDLE_THRESHOLD_S

    @property
    def propagation_rate_hz(self) -> float:
        if self.is_idle:
            return 1.0 / (self.OUTBOUND_INTERVAL_S * 4)
        return 1.0 / self.OUTBOUND_INTERVAL_S

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "propagations": self._propagation_count,
            "inbox_size": len(self._mailbox_in),
            "outbox_size": len(self._mailbox_out),
            "is_idle": self.is_idle,
            "rate_hz": round(self.propagation_rate_hz, 3),
        }
