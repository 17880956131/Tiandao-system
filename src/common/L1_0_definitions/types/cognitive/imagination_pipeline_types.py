# -*- coding: utf-8 -*-
"""想象管道类型定义 — L1 定义层版本

从 L4_0_engines.cognitive.imagination.pipeline 下沉的纯类型:
  ScoredBrainstorm / PipelineResult (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ScoredBrainstorm:
    idea: str
    feasibility: float
    novelty: float
    side_effects: float
    total_score: float
    rank: int = 0
    verified: bool = False
    contradictions: List[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    prompt: str
    candidates_generated: int
    filter_passed: int
    simulator_verified: int
    top_candidates: List[ScoredBrainstorm] = field(default_factory=list)
    total_time_ms: float = 0.0
    filter_rejects: List[str] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)


__all__ = [
    "ScoredBrainstorm",
    "PipelineResult",
]
