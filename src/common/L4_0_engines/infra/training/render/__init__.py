# -*- coding: utf-8 -*-
# [修复 2026-08-17 代码内部死引用专项] pipeline_core 中真实符号名（L3 类经别名保持旧导出名兼容）
from .pipeline_core import (
    FrameAdapter,
    L3RenderPipelineSnapshot as DeterministicSnapshot,
    MultiPassPipelinePipelineCore as MultiPassPipeline,
    L4RenderParallelEvaluator as ParallelEvaluator,
)

__all__ = [
    "FrameAdapter",
    "DeterministicSnapshot",
    "MultiPassPipeline",
    "ParallelEvaluator",
]
