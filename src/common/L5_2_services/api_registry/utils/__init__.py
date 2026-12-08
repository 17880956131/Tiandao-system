# -*- coding: utf-8 -*-
"""
utils — API 注册管工具子模块

[2026-08-01 P0-fix] 改为 PEP 562 延迟加载，与父包 api_registry/__init__.py 模式对齐。

原直接 `from .pipeline import APIKnowledgePipeline` 会在
api.integration.api_registry 首次加载时触发循环导入：
  api.integration.api_registry (line 51, URLChecker 尚未定义)
    → api_registry.utils.parser (加载 api_registry.utils.__init__)
      → api_registry.utils.pipeline (line 13)
        → api_registry.registry.checker (line 31)
          → api.integration.api_registry (PARTIAL!) → URLChecker 未定义 → FAIL

改为延迟属性访问后，`from ...utils.parser import X` 不再连带加载 pipeline，
循环依赖被打破。pipeline 仅在显式访问 APIKnowledgePipeline/get_api_kb 时按需加载，
此时 api.integration.api_registry 已完成初始化。
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

_MODULE_MAP = {
    'APIMarkdownParser': '.parser',
    'APIFormatValidator': '.parser',
    'APIKnowledgePipeline': '.pipeline',
    'get_api_kb': '.pipeline',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
