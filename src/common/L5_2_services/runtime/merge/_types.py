from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class MergeStrategy(Enum):
    NOOP = "noop"
    COPY = "copy"
    EMA = "ema"
    EWC = "ewc"
    DELTA = "delta"
    SOUP = "soup"
    HIGHWAY = "highway"
    KL_CONSTRAINED = "kl_constrained"
    ADAPTIVE = "adaptive"


@dataclass
class MergeEvent:
    event_id: str = ""
    strategy: MergeStrategy = MergeStrategy.NOOP
    source_id: str = ""
    target_id: str = ""
    alpha: float = 0.5
    keys_merged: int = 0
    divergence_before: float = 0.0
    divergence_after: float = 0.0
    timestamp: float = 0.0
    snapshot: Optional[Dict] = None

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "strategy": self.strategy.value,
            "source": self.source_id,
            "target": self.target_id,
            "alpha": self.alpha,
            "keys_merged": self.keys_merged,
            "div_before": round(self.divergence_before, 6),
            "div_after": round(self.divergence_after, 6),
            "timestamp": self.timestamp,
        }


@dataclass
class MergeConfig:
    strategy: MergeStrategy = MergeStrategy.EMA
    alpha: float = 0.5
    alpha_decay: float = 0.99
    divergence_threshold: float = 0.15
    min_samples_for_soup: int = 3
    highway_layers: int = 2
    kl_lambda: float = 0.1
    auto_select: bool = True
