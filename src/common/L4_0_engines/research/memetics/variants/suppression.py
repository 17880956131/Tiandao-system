# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
from collections import defaultdict
from typing import Dict, Set

from common.L1_0_definitions.types.meme_types import Meme


class MemeSuppression(BaseModule):
    HARD_BOOST = -0.3
    SUCCESS_REWARD = 0.05
    FAILURE_PENALTY = -0.15
    BAN_PER_KEY_ATTEMPTS = 4
    BAN_BEST_THRESHOLD = 0.15

    def __init__(self):
        self._key_attempts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._banned: Set[str] = set()

    def env_fingerprint(self, module_name: str = "", scope: str = "") -> str:
        return f"{module_name}:{scope}"

    def is_suppressed(self, meme: Meme, env: str = "",
                      signal_key: str = "") -> bool:
        if meme.id in self._banned:
            return True

        for mark in meme.epigenetic_marks:
            boost = mark.get("boost", 0)
            ctx = mark.get("context", "")

            if env and ctx == env:
                if boost <= self.HARD_BOOST:
                    return True

            elif boost <= self.HARD_BOOST and ctx == env:
                return True

        if signal_key:
            attempts = self._key_attempts.get(signal_key, {}).get(meme.id, 0)
            if attempts >= self.BAN_PER_KEY_ATTEMPTS and meme.best_score < self.BAN_BEST_THRESHOLD:
                self._banned.add(meme.id)
                return True

        return False

    def record_outcome(self, meme: Meme, env: str, success: bool,
                       score: float = 0.0, signal_key: str = ""):
        prev_boost = 0.0
        for mark in reversed(meme.epigenetic_marks):
            if mark.get("context") == env:
                prev_boost = mark.get("boost", 0)
                break

        delta = self.SUCCESS_REWARD if success else self.FAILURE_PENALTY
        new_boost = max(-1.0, min(1.0, prev_boost + delta))

        meme.epigenetic_marks.append({
            "context": env,
            "boost": new_boost,
            "reason": "success" if success else "failure",
            "score": score,
            "created_at": time.time(),
        })

        if len(meme.epigenetic_marks) > 20:
            meme.epigenetic_marks = meme.epigenetic_marks[-20:]

        if signal_key:
            self._key_attempts[signal_key][meme.id] += 1

        if success:
            meme.success_streak += 1
            meme.total_attempts += 1
            meme.best_score = max(meme.best_score, score)
        else:
            meme.success_streak = 0
            meme.total_attempts += 1

        meme.last_active_at = time.time()

    def unban(self, meme_id: str):
        self._banned.discard(meme_id)

    @property
    def banned_count(self) -> int:
        return len(self._banned)
