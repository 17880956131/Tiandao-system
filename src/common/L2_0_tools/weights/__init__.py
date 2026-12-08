# -*- coding: utf-8 -*-
"""权重管理子包 — export_bridge + provenance。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "ProvenanceTracker": ".provenance:ProvenanceTracker",
    "ProvenanceNode": ".provenance:ProvenanceNode",
    "DerivationMethod": ".provenance:DerivationMethod",
    "WeightExportBridge": ".export_bridge:WeightExportBridge",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L2_0_tools.weights' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
