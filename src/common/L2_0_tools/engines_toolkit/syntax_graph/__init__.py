# -*- coding: utf-8 -*-
"""Python 语法知识图谱子包 — base/analyzer/builder 三件套。

通过 __getattr__ 懒加载，按需导入子模块，避免启动时全量加载。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "PythonSyntaxGraph": ".builder:PythonSyntaxGraph",
    "GrammarComposer": ".analyzer:GrammarComposer",
    "SyntaxNode": "common.L1_0_definitions.types.python_syntax_graph_types:SyntaxNode",
    "SyntaxEdge": "common.L1_0_definitions.types.python_syntax_graph_types:SyntaxEdge",
    "CompositionPath": "common.L1_0_definitions.types.python_syntax_graph_types:CompositionPath",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L2_0_tools.engines_toolkit.syntax_graph' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
