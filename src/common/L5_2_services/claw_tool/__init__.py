# -*- coding: utf-8 -*-
"""
claw_tool — 工具系统子模块

金字塔沉积架构:
  - base.py: 基类 (ClawToolBase)
  - agent.py: Agent编排器 (AgentOrchestrator)
  - prompt.py: 提示词构建器 (PromptBuilder)
  - executor.py: 沙箱执行器 (SandboxRunner)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import ClawToolBase
from .types import ToolSpec, PermissionLevel
from .core import PermissionPipeline, ToolRegistry

_MODULE_MAP = {
    'ClawToolBase': '.base',
    'AgentOrchestrator': ('L4', 'common.L4_0_engines.research.claw.tool.system'),
    'PromptBuilder': '.prompt',
    'SandboxRunner': '.executor',
}

__all__ = list(_MODULE_MAP.keys()) + [
    'ToolSpec', 'ToolRegistry', 'PermissionLevel',
    'PermissionPipeline', 'get_default_registry'
]

_default_registry = None


def get_default_registry() -> ToolRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = ToolRegistry()
    return _default_registry


def __getattr__(name: str):
    if name in _MODULE_MAP:
        entry = _MODULE_MAP[name]
        if isinstance(entry, tuple) and entry[0] == 'L4':
            mod = _importlib.import_module(entry[1])
        else:
            mod = _importlib.import_module(entry, __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")