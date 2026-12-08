from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np


class MutationType(str, Enum):
    ADD_LAYER = "add_layer"
    REMOVE_LAYER = "remove_layer"
    WIDEN = "widen"
    NARROW = "narrow"
    CHANGE_ACTIVATION = "change_activation"
    ADJUST_LR = "adjust_lr"
    ADJUST_DROPOUT = "adjust_dropout"
    RECONNECT = "reconnect"
    MERGE_HEADS = "merge_heads"
    SPLIT_HEADS = "split_heads"
    NONE = "none"


@dataclass
class DeltaRecord:
    mutation_type: MutationType
    context_features: np.ndarray
    delta: float
    parent_fitness: float
    child_fitness: float
    accepted: bool
    timestamp: float = field(default_factory=time.time)


@dataclass
class MCTSNodeTypes:
    mutation_type: MutationType
    visits: int = 0
    total_delta: float = 0.0
    _avg_delta: float = 0.0
    children: List[MCTSNodeTypes] = field(default_factory=list)
    parent: Optional[MCTSNodeTypes] = None

    @property
    def avg_delta(self) -> float:
        return self._avg_delta

    @avg_delta.setter
    def avg_delta(self, value: float):
        self._avg_delta = value

    def __post_init__(self):
        if self.visits > 0 and self.total_delta != 0.0:
            self._avg_delta = self.total_delta / self.visits

    @property
    def ucb_score(self) -> float:
        if self.visits == 0 or self.parent is None:
            return float("inf")
        exploration = np.sqrt(2.0 * np.log(self.parent.visits) / max(1, self.visits))
        return self.avg_delta + exploration
