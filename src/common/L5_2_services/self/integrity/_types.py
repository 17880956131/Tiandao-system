# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class IntegrityCheck:
    passed: bool = True
    self_p: float = 0.5
    self_p_clamped: bool = False
    entropy: float = 0.3
    entropy_ok: bool = True
    coherence: float = 0.7
    coherence_ok: bool = True
    delta_self_p: float = 0.0
    delta_ok: bool = True
    norm_ok: bool = True
    action: str = "pass"
    detail: str = ""


@dataclass
class IntegrityStats:
    total_checks: int = 0
    clamps_self_p_high: int = 0
    clamps_self_p_low: int = 0
    clamps_entropy: int = 0
    clamps_delta: int = 0
    clamps_norm: int = 0
    safe_mode_triggers: int = 0
    consecutive_violations: int = 0
    last_snapshot: Optional[Dict[str, Any]] = None
