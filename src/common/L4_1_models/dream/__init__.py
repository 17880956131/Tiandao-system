# -*- coding: utf-8 -*-
"""
dream subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'DreamConsolidationPipeline': 'variants.consolidation_pipeline',
    'DreamCoreMixin': 'dream_core',
    'DreamCreativityBooster': 'variants.creativity_booster',
    'DreamDiaryEntry': 'variants.diary_generator',
    'DreamDiaryGenerator': 'variants.diary_generator',
    'DreamFrame': 'variants.generator',
    'DreamGenerator': 'variants.generator',
    'DreamNoiseEvent': 'variants.creativity_booster',
    'DreamPhase': 'variants.consolidation_pipeline',
    'DreamRealityAnchoringSystem': 'variants.reality_anchoring',
    'DreamTopology': 'variants.generator',
    'ExploredTerritory': 'variants.reality_anchoring',
    'MemoryCandidate': 'variants.consolidation_pipeline',
    'PhaseSignal': 'variants.consolidation_pipeline',
    'RealityAnchor': 'variants.reality_anchoring',
}

# ── 变体工厂 (v2.0 配置驱动) ──
from .factory import (
    get_dream_factory,
    create_dream_component,
    get_dream_class,
    list_dream_variants,
)

__all__ = [
    'DreamConsolidationPipeline',
    'DreamCoreMixin',
    'DreamCreativityBooster',
    'DreamDiaryEntry',
    'DreamDiaryGenerator',
    'DreamFrame',
    'DreamGenerator',
    'DreamNoiseEvent',
    'DreamPhase',
    'DreamRealityAnchoringSystem',
    'DreamTopology',
    'ExploredTerritory',
    'MemoryCandidate',
    'PhaseSignal',
    'RealityAnchor',
    'get_dream_factory',
    'create_dream_component',
    'get_dream_class',
    'list_dream_variants',
]

def __getattr__(name):
    """延迟加载"""
    if name in _class_module_map:
        module_name = _class_module_map[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)

    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:
        _logger.debug("__getattr__ 执行失败: %s", e)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
