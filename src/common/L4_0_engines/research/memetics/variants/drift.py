# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Dict, Optional


class MemeDrift(BaseModule):
    DRIFT_BASE_OFFSET = 0.3
    DRIFT_FLOOR_OFFSET = 0.02
    DRIFT_MATURITY_FACTOR = 10

    def __init__(self):
        self._memory_evidence: Dict[str, float] = {}

    def compute(self, niche: str, pool_size: int = 0,
                memory_evidence: Optional[float] = None) -> float:
        if memory_evidence is None:
            memory_evidence = self._memory_evidence.get(niche, 0)

        base = 1.0 / np.sqrt(max(1, pool_size) + 1)

        maturity = pool_size * self.DRIFT_MATURITY_FACTOR
        offset = self.DRIFT_BASE_OFFSET * max(0, 1.0 - memory_evidence / max(1, maturity))
        offset = max(self.DRIFT_FLOOR_OFFSET, offset)

        return min(1.0, base + offset)

    def accumulate_evidence(self, niche: str, evidence_delta: float = 0.1):
        current = self._memory_evidence.get(niche, 0)
        self._memory_evidence[niche] = min(100.0, current + evidence_delta)

    def reset(self):
        self._memory_evidence.clear()
