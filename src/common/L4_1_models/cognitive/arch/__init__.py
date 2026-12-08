# -*- coding: utf-8 -*-
"""
arch subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'CognitiveProcessingPhase': 'main',
    'LearningManager': 'learning',
    'MOSSIntegratedArchitecture': 'main',
    'ModuleInitializer': 'init',
    'ProcessingEngine': 'process',
    'ProcessingMode': 'main',
    'ProcessingResult': 'main',
    'StateManager': 'learning',
    'SystemStatus': 'main',
    'logger': 'init',
}

__all__ = [
    'CognitiveProcessingPhase',
    'LearningManager',
    'MOSSIntegratedArchitecture',
    'ModuleInitializer',
    'ProcessingEngine',
    'ProcessingMode',
    'ProcessingResult',
    'StateManager',
    'SystemStatus',
    'logger',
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
