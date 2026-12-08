# -*- coding: utf-8 -*-
"""想象引擎类型定义 — L1 定义层版本

从 L4_0_engines.cognitive.imagination.core 下沉的纯类型:
  SimulationResult / ImaginationIteration / ImaginationResult (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass
class SimulationResult:
    feasible: bool
    physics_score: float
    kg_support: float
    contradictions: List[str] = field(default_factory=list)
    detail: str = ""


@dataclass
class ImaginationIteration:
    iteration: int
    idea: str
    simulation: SimulationResult
    correction: str = ""


@dataclass
class ImaginationResult:
    prompt: str
    verified: bool
    final_idea: str
    iterations: List[ImaginationIteration] = field(default_factory=list)
    total_score: float = 0.0


__all__ = [
    "SimulationResult",
    "ImaginationIteration",
    "ImaginationResult",
]
