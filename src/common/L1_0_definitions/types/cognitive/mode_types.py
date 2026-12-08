# -*- coding: utf-8 -*-
"""认知模式枚举 — L1 定义层版本"""
from __future__ import annotations

import logging
from enum import Enum, auto
from typing import List

logger = logging.getLogger(__name__)


class CognitiveMode(Enum):
    SUBSYSTEM = auto()
    PREDICTION = auto()
    DUAL_DEMAND = auto()
    MULTIMODAL = auto()
    IIT = auto()
    QUANTUM = auto()
    MINIMAL = auto()
    EDUCATION = auto()
    COMMERCIAL = auto()
    MOBILE = auto()
    FEDERATED = auto()

    @classmethod
    def from_name(cls, name: str) -> CognitiveMode:
        try:
            return cls[name.upper()]
        except KeyError:
            logger.warning("未知 CognitiveMode: '%s', 回退为 MINIMAL", name)
            return cls.MINIMAL

    @classmethod
    def all_modes(cls) -> List[CognitiveMode]:
        return list(cls)


__all__ = ["CognitiveMode"]
