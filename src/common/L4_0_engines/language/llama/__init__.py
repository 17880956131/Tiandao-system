# -*- coding: utf-8 -*-
"""Llama 集成子包 — graph_tools / intent_router 升级。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "register_graph_tools": ".integration:register_graph_tools",
    "apply_all_llama_integrations": ".integration:apply_all_llama_integrations",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L4_0_engines.language.llama' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
