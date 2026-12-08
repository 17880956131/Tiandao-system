# -*- coding: utf-8 -*-
"""认知核心基类 - Cognitive Core Base Classes"""

from __future__ import annotations
from typing import Any  # p1-cleanup auto

from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from common.L3_0_base.base.module.module import BaseModule


class CognitiveStateField(Enum):
    """认知状态字段枚举"""
    ATTENTION = "attention"
    ENERGY = "energy"
    COHERENCE = "coherence"
    FOCUS = "focus"
    AROUSAL = "arousal"
    VALENCE = "valence"


@dataclass
class CognitiveState:
    """认知状态数据类"""
    attention: float = 0.5
    energy: float = 0.5
    coherence: float = 0.5
    focus: float = 0.5
    arousal: float = 0.5
    valence: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)
    entropy: 'Any' = None
    matrix: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'attention': self.attention,
            'energy': self.energy,
            'coherence': self.coherence,
            'focus': self.focus,
            'arousal': self.arousal,
            'valence': self.valence,
            **self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CognitiveState':
        known = {k: data[k] for k in ['attention', 'energy', 'coherence', 'focus', 'arousal', 'valence'] if k in data}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**known, extra=extra)


class BaseCognitiveCore(BaseModule):
    """认知核心基类"""

    def __init__(self, name: str = "BaseCognitiveCore",
                 memory_system: Any = None):
        super().__init__()
        self.name = name
        self.memory_system = memory_system
        self.state = CognitiveState()

    def step(self, observation: Any = None) -> CognitiveState:
        """执行一步认知更新"""
        return self.state

    def get_state(self) -> CognitiveState:
        return self.state

    def reset(self):
        self.state = CognitiveState()
