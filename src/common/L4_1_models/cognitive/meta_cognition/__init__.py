# -*- coding: utf-8 -*-
"""
meta_cognition subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_CLASS_MODULE_MAP = {
    'AdaptationMixin': 'variants.adaptation',
    'AttentionBiasMixin': 'variants.attention_bias',
    'AttentionModulationMixin': 'variants.attention_modulation',
    'MetaCognitionLayer': 'layer',
    'MetaCognitionSnapshot': 'layer',
    'MetaCognitionState': 'layer',
    'MonitoringMixin': 'variants.monitoring',
    'ReflectionMixin': 'variants.reflection',
    'ReportingMixin': 'variants.reporting',
}

__all__ = [
    'AdaptationMixin',
    'AttentionBiasMixin',
    'AttentionModulationMixin',
    'MetaCognitionLayer',
    'MetaCognitionSnapshot',
    'MetaCognitionState',
    'MonitoringMixin',
    'ReflectionMixin',
    'ReportingMixin',
]


def __getattr__(name):
    """延迟加载"""
    if name in _CLASS_MODULE_MAP:
        module_name = _CLASS_MODULE_MAP[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)

    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:
        _logger.debug("__getattr__ 执行失败: %s", e)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")