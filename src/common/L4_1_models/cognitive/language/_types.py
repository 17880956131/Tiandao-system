# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class LanguageEncoding:
    text: str
    embedding: "np.ndarray"
    tokens: List[str]
    semantic_features: Dict[str, float]
    confidence: float
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


@dataclass
class SemanticAnalysis:
    intent: str
    entities: List[str]
    keywords: List[str]
    sentiment: float
    complexity: float
    confidence: float
