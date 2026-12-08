# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class VibeStepResult:
    step_id: int
    claim: str
    verification: str
    verified: bool
    confidence: float
    self_p: float
    ent: float
    error_msg: str = ""
