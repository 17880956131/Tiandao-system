# -*- coding: utf-8 -*-
"""元认知变体 — Mixin 实现"""

import importlib

_CLASS_MODULE_MAP = {
    'AdaptationMixin': 'adaptation',
    'AttentionBiasMixin': 'attention_bias',
    'AttentionModulationMixin': 'attention_modulation',
    'MonitoringMixin': 'monitoring',
    'ReflectionMixin': 'reflection',
    'ReportingMixin': 'reporting',
}

__all__ = [
    'AdaptationMixin',
    'AttentionBiasMixin',
    'AttentionModulationMixin',
    'MonitoringMixin',
    'ReflectionMixin',
    'ReportingMixin',
]


def __getattr__(name):
    if name in _CLASS_MODULE_MAP:
        module_name = _CLASS_MODULE_MAP[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
