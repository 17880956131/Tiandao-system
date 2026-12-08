# -*- coding: utf-8 -*-
"""
trunk — 子模块
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

_MODULE_MAP = {
    'BranchModule': '.pipeline',
    'BranchRole': '.pipeline',
    'FALLBACK_CLASSES': '.pipeline',
    'ForwardMixin': '.forward_mixin',
    'GradientMixin': '.gradient_mixin',
    'SimpleTrunk_Internal': '.pipeline',
    'TextBranch_Internal': '.pipeline',
    'TiandaoTrunkPipeline': '.pipeline',
    'TrunkDataLoader': '.pipeline',
    'TrunkEpochResult': '.pipeline',
    'TrunkStepResult': '.pipeline',
    'pipeline': '.pipeline',
    'dynamic_import': '.pipeline',
    'load_trunk_from_config': '.pipeline',
    'resolve_device': '.pipeline',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
