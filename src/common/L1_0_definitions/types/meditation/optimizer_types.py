# -*- coding: utf-8 -*-
"""冥想优化器类型定义 — L1 定义层版本"""
from __future__ import annotations

from enum import Enum
from typing import Dict, Any


class SleepStage(Enum):
    AWAKE = "awake"
    NREM1 = "nrem1"
    NREM2 = "nrem2"
    NREM3 = "nrem3"
    REM = "rem"


PredictionErrorDict = Dict[str, float]
DMNCheckDict = Dict[str, Any]
ObservationDict = Dict[str, Any]
MetaStatsDict = Dict[str, float]
SessionStatsDict = Dict[str, Any]
CycleStatsDict = Dict[str, Any]
ExperimentResultDict = Dict[str, Any]

__all__ = [
    "SleepStage",
    "PredictionErrorDict",
    "DMNCheckDict",
    "ObservationDict",
    "MetaStatsDict",
    "SessionStatsDict",
    "CycleStatsDict",
    "ExperimentResultDict",
]