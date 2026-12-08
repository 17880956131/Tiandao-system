# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from typing import Optional

from common.L4_0_engines.pipelines.neuroflow.perception_neuro_legacy import NeuroVisualState
from common.L4_0_engines.pipelines.neuroflow.align import NeuroVisualAlignment
from common.L4_0_engines.pipelines.neuroflow.verify import NeuroVerificationReport
from common.L4_0_engines.pipelines.neuroflow.guard import GuardResult


@dataclass
class NeuroCycle:
    cycle_id: int
    visual_state: Optional[NeuroVisualState]
    alignment: Optional[NeuroVisualAlignment]
    verification: Optional[NeuroVerificationReport]
    guard: Optional[GuardResult]
    gateway_decision: Optional[object] = None  # GatewayDecision from consciousness_gateway
    phi_value: float = 0.0
    total_time_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
