# -*- coding: utf-8 -*-
"""许可证合规子包 — compliance + knowledge_base。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "LicenseCompliance": ".compliance:LicenseCompliance",
    "LicenseInfo": ".compliance:LicenseInfo",
    "ComplianceResult": ".compliance:ComplianceResult",
    "LicenseType": ".knowledge_base:LicenseType",
    "UseScenario": ".knowledge_base:UseScenario",
    "RestrictionLevel": ".knowledge_base:RestrictionLevel",
    "LICENSE_KNOWLEDGE_BASE": ".knowledge_base:LICENSE_KNOWLEDGE_BASE",
    "MODEL_LICENSE_MAP": ".knowledge_base:MODEL_LICENSE_MAP",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L2_0_tools.licensing' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
