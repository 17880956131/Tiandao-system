# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from enum import Enum


class MotorMode(Enum):
    SPEAK       = "speak"
    DESKTOP     = "desktop"
    API_CALL    = "api_call"
    INTERNAL    = "internal"
    MEMORY_WRITE= "memory"
    DREAM       = "dream"
    MOTOR       = "motor"   # [P898-续 2026-10-27] 硬件动作（云台/电机），经 HardwareActionBridge → gateway


@dataclass
class MotorCommand:
    mode: MotorMode
    content: str
    confidence: float
    action_trigger: str
    expected_reward: float
    timestamp: float = field(default_factory=time.time)
