# -*- coding: utf-8 -*-
"""
可视化模块 - 透传至 visual/（权威实现）

本模块保留向后兼容性，所有可视化功能统一由 vision.visual 提供。
"""
import logging
_logger = logging.getLogger(__name__)

# ArchitectureRenderer 空壳已删除，无权威实现，置 None 保持向后兼容
ArchitectureRenderer = None
try:
    from common.L4_0_engines.vision.visual import (
        LISPVidualizer,
        ArchitectureExporter,
        render_architecture,
        export_architecture,
        GeneSequenceVisualizer,
        TargetMatrixVisualizer,
        GeneticBlueprintGenerator,
        CoreVisualProcessor,
        VisionEncoder,
        VisualCognitivePipeline,
        SemanticFeature,
        WaveValue,
        SpikeSequence,
        VisualCognitiveState,
        get_submodule,
        list_submodules,
        get_module_info,
    )
except ImportError as e:
    _logger.debug("__init__ 执行失败: %s", e)
    LISPVidualizer = None
    ArchitectureExporter = None
    render_architecture = None
    export_architecture = None
    GeneSequenceVisualizer = None
    TargetMatrixVisualizer = None
    GeneticBlueprintGenerator = None
    CoreVisualProcessor = None
    VisionEncoder = None
    VisualCognitivePipeline = None
    SemanticFeature = None
    WaveValue = None
    SpikeSequence = None
    VisualCognitiveState = None
    get_submodule = None
    list_submodules = None
    get_module_info = None

from .vis_highlight import HighlightRenderer

GeneticVisualizer = GeneSequenceVisualizer


def create_target_matrix_visualizer():
    return TargetMatrixVisualizer() if TargetMatrixVisualizer else None


__all__ = [
    "ArchitectureRenderer", "LISPVidualizer", "ArchitectureExporter",
    "render_architecture", "export_architecture",
    "GeneSequenceVisualizer", "TargetMatrixVisualizer",
    "GeneticBlueprintGenerator", "GeneticVisualizer",
    "CoreVisualProcessor", "VisionEncoder",
    "VisualCognitivePipeline", "SemanticFeature", "WaveValue",
    "SpikeSequence", "VisualCognitiveState",
    "get_submodule", "list_submodules", "get_module_info",
    "create_target_matrix_visualizer",
    "HighlightRenderer",
]
