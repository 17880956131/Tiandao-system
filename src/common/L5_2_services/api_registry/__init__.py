# -*- coding: utf-8 -*-
"""
api_registry — API 注册管子模块

金字塔沉积架构:
  - base.py: 基类 (APIBaseModule)
  - types.py: 数据类型 (APIEntry)
  - registry/: 端点注册子模块
    - endpoint_registry.py: 端点注册表 (APIRegistry, EndpointEntry)
    - checker.py: HTTP存活检测器 (URLChecker)
  - knowledge/: 知识库子模块
    - knowledge.py: 知识库索引 (APIKnowledgeBase)
    - kb_integration.py: 知识库集成工具注册
  - utils/: 工具子模块
    - parser.py: Markdown解析器 (APIMarkdownParser, APIFormatValidator)
    - pipeline.py: 数据管线 (APIKnowledgePipeline, get_api_kb)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import APIBaseModule

_MODULE_MAP = {
    'APIBaseModule': '.base',
    'APIEntry': '.types',
    'APIMarkdownParser': '.utils.parser',
    'APIFormatValidator': '.utils.parser',
    'URLChecker': '.registry.checker',
    'APIKnowledgeBase': '.knowledge.knowledge',
    'APIKnowledgePipeline': '.utils.pipeline',
    'get_api_kb': '.utils.pipeline',
    'APIRegistry': '.registry.endpoint_registry',
    'EndpointEntry': '.registry.endpoint_registry',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")