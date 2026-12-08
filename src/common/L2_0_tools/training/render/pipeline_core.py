# -*- coding: utf-8 -*-
"""
pipeline_core — 从 render_pipeline_core 重导出（避免重复定义）
"""
from .render_pipeline_core import (
    DeterministicSnapshot,
    MultiPassPipeline,
    ParallelEvaluator,
    FrameAdapter,
    PaintingFrameAdapter,
    CognitiveFrameAdapter,
    TripleEvaluationFrameAdapter,
)
from common.L2_0_tools.tools_core.cache_core import CacheEntry


# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class RenderPipelineCore: pass


__all__ = [
    "RenderPipelineCore",
    "DeterministicSnapshot",
    "MultiPassPipeline",
    "ParallelEvaluator",
    "FrameAdapter",
    "PaintingFrameAdapter",
    "CognitiveFrameAdapter",
    "TripleEvaluationFrameAdapter",
    "CacheEntry",
]
