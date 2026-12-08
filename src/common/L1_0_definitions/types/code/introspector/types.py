# -*- coding: utf-8 -*-
"""天道代码自省引擎 — 类型系统与 Python 提取器配置

定义 CodeGraph 兼容的节点/边类型、引用解析类型和 Python AST 提取器配置。
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class NodeKind(str, Enum):
    """符号节点类型 — CodeGraph NodeKind 22 种 → 精简为 12 种"""
    FILE = "file"
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    PROPERTY = "property"
    VARIABLE = "variable"
    CONSTANT = "constant"
    IMPORT = "import"
    DECORATOR = "decorator"
    PARAMETER = "parameter"
    UNKNOWN = "unknown"


class EdgeKind(str, Enum):
    """边关系类型 — CodeGraph EdgeKind 12 种"""
    CONTAINS = "contains"
    CALLS = "calls"
    IMPORTS = "imports"
    EXPORTS = "exports"
    EXTENDS = "extends"
    REFERENCES = "references"
    DECORATES = "decorates"
    RETURNS = "returns"
    TYPE_OF = "type_of"
    INSTANTIATES = "instantiates"


from common.L2_0_tools._types import Provenance


@dataclass
class UnresolvedRef:
    """未解析引用 — CodeGraph extractCall 产物"""
    from_node: str
    ref_name: str
    ref_kind: str = "calls"
    loc_line: int = 0
    loc_file: str = ""
    metadata: Dict = field(default_factory=dict)


@dataclass
class ResolutionCandidate:
    """解析候选 — CodeGraph matchByExactName"""
    node_id: str
    name: str
    kind: str
    score: float = 0.0
    match_type: str = ""


@dataclass
class PythonExtractor:
    """Python AST 提取器配置 — 对应 CodeGraph LanguageExtractor 接口

    CodeGraph 设计中每种语言仅 50-100 行配置,
    包含 15+ 字段控制 AST 遍历行为.
    """

    FUNCTION_TYPES = {ast.FunctionDef, ast.AsyncFunctionDef}
    CLASS_TYPES = {ast.ClassDef}
    METHOD_TYPES = {ast.FunctionDef, ast.AsyncFunctionDef}
    IMPORT_TYPES = {ast.Import, ast.ImportFrom}
    CALL_TYPES = {ast.Call}
    VARIABLE_TYPES = {ast.Assign, ast.AnnAssign}
    DECORATOR_TYPES = {type(None)}

    NAME_FIELD = "name"
    BODY_FIELD = "body"
    PARAMS_FIELD = "args"

    PYTHON_BUILTINS = {
        "print", "len", "range", "int", "str", "float", "list", "dict",
        "set", "tuple", "bool", "type", "isinstance", "hasattr", "getattr",
        "setattr", "super", "enumerate", "zip", "map", "filter", "sorted",
        "reversed", "open", "input", "abs", "min", "max", "sum", "any", "all",
        "round", "pow", "divmod", "ord", "chr", "hex", "oct", "bin",
        "id", "dir", "vars", "__import__", "staticmethod", "classmethod",
        "property", "Exception", "ValueError", "TypeError", "KeyError",
        "IndexError", "AttributeError", "RuntimeError", "NotImplementedError",
        "True", "False", "None", "self", "cls",
        "np", "pd", "numpy", "pandas", "math", "time", "os", "sys",
        "json", "re", "datetime", "collections", "functools", "itertools",
    }

    BUILTIN_MODULES = {
        "numpy", "pandas", "torch", "tensorflow", "keras",
        "flask", "django", "fastapi", "websockets", "PIL",
        "matplotlib", "seaborn", "scipy", "sklearn",
        "cv2", "opencv", "transformers", "tokenizers",
        "requests", "urllib3", "aiohttp", "httpx",
        "sqlalchemy", "pymongo", "redis",
        "celery", "kafka", "rabbitmq",
    }

    IGNORE_DIRS = {
        "__pycache__", ".git", ".venv", "venv", "node_modules",
        ".mypy_cache", ".pytest_cache", ".tox", "dist", "build",
        "backup", "reference_data", "__pycache__",
        ".claude", "logs", "assets", "scripts",
    }

    IGNORE_FILES = {"__init__.py", "setup.py", "conftest.py"}
