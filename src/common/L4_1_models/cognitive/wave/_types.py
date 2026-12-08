#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
波值分析模块类型定义
"""
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List


class WaveType(Enum):
    PRESET = "preset"
    ACTUAL = "actual"
    AVERAGE = "average"


@dataclass
class WaveData:
    frequency: float
    amplitude: float
    phase: float
    pattern: List[float]
    wave_type: WaveType
    timestamp: float = None
    apple_features: Dict[str, Any] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
        if self.apple_features is None:
            self.apple_features = {}
