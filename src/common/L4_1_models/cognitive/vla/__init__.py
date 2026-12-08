# -*- coding: utf-8 -*-
"""
vla subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'ActionReasonablenessChecker': 'core',
    'AdaptiveFeatureSelector': 'core',
    'DynamicConnectionLayer': 'core',
    'DynamicRouter': 'core',
    'EnhancedVLACircuitFusion': 'circuit_fusion',
    'FeedbackController': 'core',
    'LanguageEncoder': 'core',
    'ReasoningResult': 'core',
    'UnifiedVLAModel': 'core',
    'VLACircuitFusionProcessor': 'circuit_fusion',
    'VLAFeatures': 'core',
    'VLAProcessorMixin': 'core',
    'VLASystem': 'system',
}

__all__ = [
    'ActionReasonablenessChecker',
    'AdaptiveFeatureSelector',
    'DynamicConnectionLayer',
    'DynamicRouter',
    'EnhancedVLACircuitFusion',
    'FeedbackController',
    'LanguageEncoder',
    'ReasoningResult',
    'UnifiedVLAModel',
    'VLACircuitFusionProcessor',
    'VLAFeatures',
    'VLAProcessorMixin',
    'VLASystem',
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
