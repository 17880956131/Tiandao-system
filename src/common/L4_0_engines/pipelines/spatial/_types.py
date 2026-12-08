# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from typing import Optional

from .perception import PerceptionResult
from .reasoning import ReasoningResult
from .generation import GenerationResult


@dataclass
class SpatialCycle:
    cycle_id: int
    perception: Optional[PerceptionResult]
    reasoning: Optional[ReasoningResult]
    generation: Optional[GenerationResult]
    map_entities: int = 0
    map_grid_cells: int = 0
    spatial_consistency: float = 0.5
    phi_value: float = 0.0
    total_time_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
