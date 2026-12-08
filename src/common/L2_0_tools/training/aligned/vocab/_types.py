from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np


class EmbedSegment(Enum):
    PRETRAINED = "pretrained"
    DYNAMIC = "dynamic"


@dataclass
class OOVEntry:
    word: str
    count: int = 0
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    context_tokens: List[str] = field(default_factory=list)
    suggested_embedding: Optional[np.ndarray] = None

    def bump(self, ctx: Optional[List[str]] = None):
        self.count += 1
        self.last_seen = time.time()
        if ctx:
            for t in ctx[:5]:
                if t not in self.context_tokens:
                    self.context_tokens.append(t)


@dataclass
class VocabUpdateEvent:
    word: str
    system_id: int
    init_method: str
    init_source: str
    cos_sim_to_source: float
    timestamp: float = field(default_factory=time.time)
