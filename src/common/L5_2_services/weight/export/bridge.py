# -*- coding: utf-8 -*-
"""
权重导出桥接器 — 薄壳

正本: common/L2_0_tools/weights/export_bridge.py
L5 扩展: 基类从 ToolBase 换为 BaseModule

整改记录:
  - 2026-07-09: 98.7% 重复 L2 版本，改为薄壳继承
"""
from __future__ import annotations
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

from common.L3_0_base import BaseModule
from common.L2_0_tools.weights.export_bridge import (
    ExportFormat,
    ExportQuantLevel,
    ExportEntry,
    HAS_TORCH,
    WeightExportBridge as _WeightExportBridge,
    HybridInferenceOrchestrator as _HybridInferenceOrchestrator,
    WeightSyncScheduler as _WeightSyncScheduler,
)


from common.L2_0_tools.weights.export_bridge import WeightExportBridge


from common.L2_0_tools.weights.export_bridge import HybridInferenceOrchestrator


from common.L2_0_tools.weights.export_bridge import WeightSyncScheduler


__all__ = [
    "ExportFormat", "ExportQuantLevel", "ExportEntry",
    "WeightExportBridge", "HybridInferenceOrchestrator",
    "WeightSyncScheduler", "HAS_TORCH",
]
