# -*- coding: utf-8 -*-
from __future__ import annotations
r"""视觉→认知闭环自适应学习系统 — re-export 桥接壳（向后兼容）

原实现已下沉到 L4（引擎真身，依赖全在 L4/L3）：
  common.L4_0_engines.vision.cognitive.closed_loop

保留本文件仅为向下兼容。新代码请直接 import L4 路径。
"""

from common.L4_0_engines.vision.cognitive.closed_loop import (  # noqa: F401 — re-export
    DiscrepancyType,
    CorrectionAction,
    AlignedSource,
    Discrepancy,
    ClosedLoopResult,
    TriSourceAligner,
    DiscrepancyDetector,
    AdaptiveCorrectionEngine,
    ClosedLoopVisualLearn,
    create_closed_loop,
    demo_apple_scenario,
)

__all__ = [
    "DiscrepancyType", "CorrectionAction",
    "AlignedSource", "Discrepancy", "ClosedLoopResult",
    "TriSourceAligner", "DiscrepancyDetector",
    "AdaptiveCorrectionEngine", "ClosedLoopVisualLearn",
    "create_closed_loop", "demo_apple_scenario",
]
