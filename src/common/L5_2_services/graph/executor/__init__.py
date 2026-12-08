# -*- coding: utf-8 -*-
"""计算图执行器模块"""
from __future__ import annotations

from .scheduler import (
    GraphMemoryPlanner,
    SamplerPipeline,
    PrecisionAdapter,
)
from .graph_executor_types import (
    ComputeNode,
    FreeBlock,
    MemoryBlock,
    PrecisionLevel,
    PrecisionProfile,
)

try:
    from common.L4_0_engines.knowledge.graph.executor import (
        GraphExecutor,
        LlamaPatternsEngine,
        get_llama_engine,
    )
except ImportError:
    GraphExecutor = None
    LlamaPatternsEngine = None
    get_llama_engine = None

__all__ = [
    "GraphMemoryPlanner",
    "GraphExecutor",
    "ComputeNode",
    "SamplerPipeline",
    "PrecisionAdapter",
    "PrecisionLevel",
    "LlamaPatternsEngine",
    "get_llama_engine",
    "FreeBlock",
    "MemoryBlock",
    "PrecisionProfile",
]