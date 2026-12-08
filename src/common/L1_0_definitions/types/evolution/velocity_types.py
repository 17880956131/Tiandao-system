# -*- coding: utf-8 -*-
"""进化速率限制器类型定义 — 从 L4 下沉到 L1"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict


class VelocityVerdict(Enum):
    PROCEED = "proceed"
    SLOW_DOWN = "slow_down"
    COOLING_OFF = "cooling_off"
    ROLLBACK_REQUIRED = "rollback_required"
    FROZEN = "frozen"


class EvolutionDimension(Enum):
    PARAMETER_DELTA = "parameter_delta"
    ARCHITECTURE_COMPLEXITY = "architecture_complexity"
    COGNITIVE_CAPABILITY = "cognitive_capability"
    SELF_MODIFICATION = "self_modification"
    KNOWLEDGE_ACQUISITION = "knowledge_acquisition"
    EMERGENT_BEHAVIOR = "emergent_behavior"


@dataclass
class VelocitySample:
    dimension: EvolutionDimension
    value: float
    timestamp: float = field(default_factory=time.time)
    cycle_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VelocitySnapshot:
    snapshot_id: str
    cycle_id: str
    dimension_values: Dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    cumulative_state: Dict[str, Any] = field(default_factory=dict)
