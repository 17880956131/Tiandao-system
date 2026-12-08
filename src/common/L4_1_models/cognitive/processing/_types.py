# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FactNode:
    entity_id: str
    attribute: str = ""
    value: Any = None
    confidence: float = 1.0
    source: str = "system"
    verified: bool = False
    valid_from: float = 0.0
    valid_to: float = float("inf")
    jdn: int = 0

    @property
    def is_time_valid(self, current_jdn: int) -> bool:
        return self.valid_from <= current_jdn <= self.valid_to


@dataclass
class EventRecord:
    event_id: str
    event_type: str = ""
    participants: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    tick: int = 0
    predecessor: Optional[str] = None
    successor: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
