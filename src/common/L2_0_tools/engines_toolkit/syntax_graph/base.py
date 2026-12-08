"""
Python 语法知识图谱模块 - re-export 壳

将类型、图构建器和分析器组合导出，保持向后兼容。
"""
from __future__ import annotations

from common.L1_0_definitions.types.python.syntax.graph.types import (
    SyntaxNode,
    SyntaxEdge,
    CompositionPath,
    _SYNTAX_NODES,
    _SYNTAX_EDGES,
    CONCEPT_TO_NODES,
)
from .builder import PythonSyntaxGraph
from .analyzer import GrammarComposer


__all__ = [
    "SyntaxNode",
    "SyntaxEdge",
    "CompositionPath",
    "_SYNTAX_NODES",
    "_SYNTAX_EDGES",
    "CONCEPT_TO_NODES",
    "PythonSyntaxGraph",
    "GrammarComposer",
]
