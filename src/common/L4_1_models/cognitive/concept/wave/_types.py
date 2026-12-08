#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
概念词汇波动类型定义
"""
import time
from dataclasses import dataclass
from typing import List


@dataclass
class ConceptWave:
    concept: str
    frequency: float
    amplitude: float
    phase: float
    pattern: List[float]
    confidence: float
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
