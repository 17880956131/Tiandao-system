# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import random
from typing import Any, Dict, List, Set

from common.L1_0_definitions.types.meme_types import MemeScope
import importlib
_pool_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.pool")
MemePool = getattr(_pool_mod, "MemePool")
_propagator_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.propagator")
MemePropagator = getattr(_propagator_mod, "MemePropagator")
_solidifier_mod = importlib.import_module("common.L4_0_engines.research.memetics.variants.solidifier")
MemeSolidifier = getattr(_solidifier_mod, "MemeSolidifier")
from common.L4_0_engines.evolution.engine import SignalExtractor


class MemeScheduler(BaseModule):
    MIN_SLEEP_MS = 2000
    MAX_SLEEP_MS = 300000
    IDLE_THRESHOLD_MS = 500
    CYCLE_TIMEOUT_S = 2700
    MAX_CYCLES = 100
    SATURATION_STEADY_MULT = 4
    SATURATION_APPROACH_MULT = 2
    JITTER_MAX_MS = 250

    def __init__(self, propagator: MemePropagator,
                 pool: MemePool, solidifier: MemeSolidifier):
        self.propagator = propagator
        self.pool = pool
        self.solidifier = solidifier
        self._current_sleep_ms = self.MIN_SLEEP_MS
        self._cycle_count = 0
        self._consecutive_failures = 0
        self._pending_gate = False
        self._last_cycle_start = 0.0
        self._signals_history: List[Set[str]] = []

    def cycle(self, module_states: Dict[str, Any]) -> Dict[str, Any]:
        self._cycle_count += 1
        self._last_cycle_start = time.time()
        cycle_start = self._last_cycle_start

        if self._pending_gate:
            return {"status": "pending_gate", "sleep_ms": 120000}

        outcome = {"status": "ok", "actions": [], "sleep_ms": self.MIN_SLEEP_MS}

        sig_extractor = SignalExtractor()
        signals = sig_extractor.extract(module_states)
        signal_keys = set(s.key for s in signals)
        self._signals_history.append(signal_keys)

        saturation_mult = 1
        if "force_steady_state" in signal_keys:
            saturation_mult = self.SATURATION_STEADY_MULT
            outcome["saturation"] = "steady_state"
        elif "evolution_saturation" in signal_keys:
            saturation_mult = self.SATURATION_APPROACH_MULT
            outcome["saturation"] = "approaching"

        activated_memes = self.pool.get_by_scope(MemeScope.COGNITIVE)
        propagated = 0
        for meme in activated_memes[:5]:
            env = self.propagator.suppression.env_fingerprint(
                module_name="tiandao", scope=meme.scope.value
            )
            if self.propagator.suppression.is_suppressed(meme, env):
                continue

            drift = self.propagator.drift.compute(
                meme.niche, self.pool.size, meme.age_cycles
            )

            infected = self.propagator.propagate(
                meme, [MemeScope.COGNITIVE, MemeScope.PERCEPTION],
                mutation_rate=drift * 0.3
            )
            meme.age_cycles += 1
            propagated += infected

            if infected == 0:
                self._consecutive_failures += 1
            else:
                self._consecutive_failures = 0
                self.propagator.drift.accumulate_evidence(meme.niche, 0.1)

        outcome["propagated"] = propagated
        outcome["active_memes"] = len(activated_memes)

        for niche in list(self.pool._by_niche.keys()):
            eliminated = self.pool.niche_competition(niche)
            if eliminated:
                outcome.setdefault("eliminated", []).extend(
                    m.name for m in eliminated
                )

        removed = self.pool.cleanup_dormant()
        if removed:
            outcome["cleaned_up"] = len(removed)

        dt = (time.time() - cycle_start) * 1000
        if propagated == 0 or dt < self.IDLE_THRESHOLD_MS:
            self._current_sleep_ms = min(
                self.MAX_SLEEP_MS, self._current_sleep_ms * 2
            )
        else:
            self._current_sleep_ms = self.MIN_SLEEP_MS

        jitter = random.randint(0, self.JITTER_MAX_MS)
        total_sleep = int((self._current_sleep_ms + jitter) * saturation_mult)

        if self.propagator.is_idle:
            total_sleep = max(total_sleep, self.MAX_SLEEP_MS // 2)
            outcome["omls"] = "idle_explore"

        if self._cycle_count >= self.MAX_CYCLES:
            outcome["status"] = "suicide"
            outcome["reason"] = f"max_cycles={self.MAX_CYCLES}"

        outcome["sleep_ms"] = total_sleep
        outcome["cycle"] = self._cycle_count
        outcome["pool_size"] = self.pool.size
        outcome["diversity"] = round(self.pool.diversity_index(), 3)

        if any(not m.is_solidified and m.best_score > self.solidifier.MIN_PUBLISH_SCORE
               for m in self.pool._memes.values()):
            self._pending_gate = True
        else:
            self._pending_gate = False

        return outcome

    def complete_pending(self):
        for meme in self.pool._memes.values():
            if (not meme.is_solidified and
                    meme.best_score >= self.solidifier.MIN_PUBLISH_SCORE and
                    meme.success_streak >= self.solidifier.SELF_PR_MIN_STREAK):
                self.solidifier.solidify(meme)

        self._pending_gate = False

    @property
    def is_saturated(self) -> bool:
        return self._current_sleep_ms >= self.MAX_SLEEP_MS * 0.8

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "cycles": self._cycle_count,
            "sleep_ms": self._current_sleep_ms,
            "pending_gate": self._pending_gate,
            "is_idle": self.propagator.is_idle,
            "is_saturated": self.is_saturated,
            "consecutive_failures": self._consecutive_failures,
            "propagation_rate": self.propagator.propagation_rate_hz,
        }
