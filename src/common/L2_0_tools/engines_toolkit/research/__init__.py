# -*- coding: utf-8 -*-
"""研究子包 — 假设生成器 + 研究程序。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "ResearchHypothesis": ".hypothesis:ResearchHypothesis",
    "ResearchHypothesisGenerator": ".hypothesis:ResearchHypothesisGenerator",
    "ResearchProgram": ".program:ResearchProgram",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L2_0_tools.engines_toolkit.research' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
