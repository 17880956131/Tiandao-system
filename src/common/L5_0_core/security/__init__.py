# -*- coding: utf-8 -*-
"""security — 子模块"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import SecurityBase

_MODULE_MAP = {
    'SecurityBase': '.base',
    'AIThreatAlertSystem': '.detection.alert_system',
    'AIBehaviorAnalyzer': '.detection.behavior_analyzer',
    'AISecurityDefenseCore': '.defense.defense_core',
    'ModelIntegrityVerifier': '.verification.integrity_verifier',
    'TianbingAgent': '.ops.army',
    'TianbingArmy': '.ops.army',
    'TiandunShield': '.ops.shield',
    'TianlaoPrison': '.ops.prison',
    'TianmaoSpear': '.ops.spear',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

