# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict


class BranchRole(Enum):
    VISION = auto()
    AUDIO = auto()
    TOUCH = auto()
    TEXT = auto()
    KNOWLEDGE = auto()
    REINFORCE = auto()


@dataclass
class BranchModule:
    module_id: str
    module: Any
    role: BranchRole
    trainable: bool = True
    lr_scale: float = 1.0
    loss_weight: float = 1.0
    enabled: bool = True
    forward_fn: Any = None


@dataclass
class TrunkStepResult:
    step: int
    total_loss: float
    branch_losses: Dict[str, float] = field(default_factory=dict)
    branch_grads: Dict[str, float] = field(default_factory=dict)
    coherence: float = 0.5
    entropy: float = 0.3
    purity: float = 0.5
    ms: float = 0.0


@dataclass
class TrunkEpochResult:
    epoch: int
    avg_loss: float
    best_loss: float
    branch_losses: Dict[str, float] = field(default_factory=dict)
    samples_processed: int = 0
    ms: float = 0.0


ROLE_MAP = {
    "vision": BranchRole.VISION,
    "audio": BranchRole.AUDIO,
    "touch": BranchRole.TOUCH,
    "text": BranchRole.TEXT,
    "knowledge": BranchRole.KNOWLEDGE,
    "reinforce": BranchRole.REINFORCE,
}
