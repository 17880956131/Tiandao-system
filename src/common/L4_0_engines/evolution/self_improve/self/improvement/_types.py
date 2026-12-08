# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class InsightEntry:
    topic: str
    layer: str
    pointer: str
    summary: str = ""
    verified: bool = True
    created_at: float = field(default_factory=time.time)
    access_count: int = 0
