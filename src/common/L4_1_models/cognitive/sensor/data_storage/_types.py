# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class SensorData:
    data_type: str
    data: Any
    timestamp: float
    source: str
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
        if self.metadata is None:
            self.metadata = {}
