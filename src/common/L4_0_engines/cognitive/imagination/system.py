# -*- coding: utf-8 -*-
"""ImaginationSystem — 将幻觉转化为可控想象力 (re-export shell)

核心逻辑已拆分到:
  _imagination_core.py  — CreativeGenerator, RealitySimulator, CreativeReflector
  _imagination_pipeline.py — ImaginationSystem, BrainstormFilter, BrainstormPipeline

本文件仅作为向下兼容的 re-export 壳。
"""
from __future__ import annotations

from common.L4_0_engines.cognitive.imagination.core import (
    CreativeGenerator,
    RealitySimulator,
    CreativeReflector,
    SimulationResult,
    ImaginationIteration,
    ImaginationResult,
)

from common.L4_0_engines.cognitive.imagination.pipeline import (
    ImaginationSystem,
    BrainstormFilter,
    BrainstormPrioritizer,
    ScoredBrainstorm,
    BrainstormPipeline,
    PipelineResult,
)

__all__ = [
    "CreativeGenerator", "RealitySimulator", "CreativeReflector",
    "ImaginationSystem", "ImaginationResult", "SimulationResult",
    "ImaginationIteration",
    "BrainstormFilter", "BrainstormPrioritizer", "ScoredBrainstorm",
    "BrainstormPipeline", "PipelineResult",
]
