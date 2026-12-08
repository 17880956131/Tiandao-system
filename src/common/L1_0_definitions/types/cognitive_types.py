"""认知类型定义 — L1 定义层版本"""

import time
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
from enum import Enum


from common.L1_0_definitions.types.cognitive.arch.types import ProcessingMode


class CognitiveModelState(Enum):
    PERCEPTION = "perception",
    THOUGHT = "thought",
    REFLECTION = "reflection",
    CREATION = "creation",
    SPATIO_TEMPORAL = "spatio_temporal"


@dataclass
class WavePattern:
    frequency: float
    amplitude: float
    phase: float
    pattern: List[float]
    state: CognitiveModelState
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


@dataclass
class SpatioTemporalState:
    time_point: float
    time_context: Dict[str, Any]
    space_point: Tuple[float, float, float]
    space_context: Dict[str, Any]
    spatial_relations: Dict[str, Any]
    temporal_relations: Dict[str, Any]
    spatio_temporal_pattern: List[float]
    confidence: float = 0.0
    timestamp: float = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
