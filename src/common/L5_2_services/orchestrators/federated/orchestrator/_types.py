# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class FederatedGradient:
    client_id: str
    timestamp: float
    gradients: Dict[str, np.ndarray]
    metrics: Dict[str, float]
    signature: str = ""
    noise_epsilon: float = 0.5


@dataclass
class AggregationReport:
    num_clients: int
    accepted: int
    rejected: int
    merged_keys: int
    avg_scale: float
    timestamp: float = field(default_factory=time.time)
