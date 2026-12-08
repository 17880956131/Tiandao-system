# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class FeedbackSignal:
    step: int
    timestamp: float = field(default_factory=time.time)
    loss: float = 0.0
    accuracy: float = 0.0
    throughput: float = 0.0
    latency_ms: float = 0.0
    rejection_rate: float = 0.0
    custom_metrics: Dict[str, float] = field(default_factory=dict)


from common.L1_0_definitions.types.cognitive.loop_components import LoopMetrics
