# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class CausalRelation:
    cause: str
    effect: str
    strength: float
    confidence: float
    mechanism: str
    timestamp: float = 0.0
    conditions: 'Any' = None
    delay: 'Any' = None

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class CounterfactualResult:
    factual: Dict[str, Any]
    counterfactual: Dict[str, Any]
    difference: Dict[str, float]
    confidence: float
    explanation: str
