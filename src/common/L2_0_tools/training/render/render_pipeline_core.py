# -*- coding: utf-8 -*-
"""
render_pipeline_core — 薄壳重导出
类型已上移到 L3_0_base.render.pipeline_core
"""
from common.L2_0_tools.training.evaluation.parallel_evaluator import L2TrainingParallelEvaluator
ParallelEvaluator = L2TrainingParallelEvaluator  # [修复 2026-08-17 代码内部死引用专项] 补别名导出
# [修复 2026-08-17 代码内部死引用专项] L3 base 真实类名：L3RenderPipelineSnapshot / MultiPassPipelinePipelineCore
from common.L3_0_base.render.pipeline_core import (
    FrameAdapter,
    L3RenderPipelineSnapshot as DeterministicSnapshot,
    MultiPassPipelinePipelineCore as MultiPassPipeline,
)


from common.L4_0_engines.infra.training.render.pipeline_core import CognitiveFrameAdapter


from common.L4_0_engines.infra.training.render.pipeline_core import PaintingFrameAdapter


from common.L4_0_engines.infra.training.render.pipeline_core import TripleEvaluationFrameAdapter


__all__ = [
    "FrameAdapter",
    "DeterministicSnapshot",
    "MultiPassPipeline",
    "CognitiveFrameAdapter",
    "PaintingFrameAdapter",
    "TripleEvaluationFrameAdapter",
    "ParallelEvaluator",
]
