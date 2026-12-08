# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np


class PartitionSearchMethod(Enum):
    EXHAUSTIVE = "exhaustive"
    HEURISTIC = "heuristic"
    SPECTRAL = "spectral"
    RANDOM_SAMPLING = "random_sampling"


@dataclass
class ToolSignature:
    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    call_limit_per_minute: int = 60
    requires_confirmation: bool = False


@dataclass
class IITPartition:
    partition_a: List[int]
    partition_b: List[int]
    phi_value: float
    method: PartitionSearchMethod
    timestamp: float = field(default_factory=time.time)


@dataclass
class IITState:
    phi_max: float
    phi_current: float
    phi_effective: float
    partition: Optional[IITPartition]
    phi_trajectory: List[float]
    state_matrix: np.ndarray
    causal_matrix: np.ndarray
    complexity: float
    integration_ratio: float
    entropy: float
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self):
        if isinstance(self.phi_trajectory, list):
            pass
        if isinstance(self.state_matrix, list):
            self.state_matrix = np.array(self.state_matrix, dtype=np.float32)
        if isinstance(self.causal_matrix, list):
            self.causal_matrix = np.array(self.causal_matrix, dtype=np.float32)


@dataclass
class CameraFrame:
    frame: np.ndarray
    timestamp: float
    camera_id: int
    metadata: Optional[Dict[str, Any]] = None
