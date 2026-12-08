# -*- coding: utf-8 -*-
"""
code_execution — 代码执行子模块

金字塔沉积架构:
  - base.py: 基类 (CodeExecutionBase)
  - sandbox.py: 重导出壳 (从 engines/infra/code/ 迁移)
  - sandbox_executor.py: 沙箱执行器 (CodeExecutionSandbox, SandboxExecution)
"""
from __future__ import annotations
import sys as _sys
import importlib as _importlib

from .base import CodeExecutionBase

_MODULE_MAP = {
    'CodeExecutionBase': '.base',
    'CodeExecutionSandbox': '.sandbox_executor',
    'SandboxExecution': '.sandbox_executor',
}

__all__ = list(_MODULE_MAP.keys())


def __getattr__(name: str):
    if name in _MODULE_MAP:
        mod = _importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")