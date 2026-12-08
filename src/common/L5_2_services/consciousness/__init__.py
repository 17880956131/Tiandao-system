# -*- coding: utf-8 -*-
"""
consciousness — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

_MODULE_MAP = {
    'ConsciousStateSnapshot': '.memory.continuity_memory',
    'ConsciousnessLoop': '.continuous_loop',
    'ConsciousnessMeme': '.meme_bridge',
    'ConsciousnessMemeOrchestrator': '.meme_bridge',
    'ConsciousnessMemePool': '.meme_bridge',
    'EnsembleTrainingMixin': '.training.ensemble_training',
    'SessionStateManager': '.memory.continuous_session',
    'get_consciousness_meme_orch': '.meme_bridge',
    'continuity_memory': '.memory.continuity_memory',
    'start_conscious_system': '.continuous_loop',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
