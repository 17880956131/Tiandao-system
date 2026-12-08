# -*- coding: utf-8 -*-
"""
tracker subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'EnvironmentDetector': 'environment',
    'ImageEnhancer': 'image_enhancer',
    'TargetMatrixTracker': 'main',
    'TrackerAlgorithm': 'algorithm',
    'TrackerLearner': 'learner',
    'create_target_matrix_tracker': 'main',
}

__all__ = [
    'EnvironmentDetector',
    'ImageEnhancer',
    'TargetMatrixTracker',
    'TrackerAlgorithm',
    'TrackerLearner',
    'create_target_matrix_tracker',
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
