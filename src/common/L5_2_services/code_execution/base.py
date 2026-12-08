# -*- coding: utf-8 -*-
"""Code Execution 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下

包含:
  - CodeExecutionBase: 代码执行系统所有模块的根基类
  - SandboxExecution: 执行记录数据类
  - CodeExecutionSandbox: 代码执行沙箱
"""
from __future__ import annotations

from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional


class CodeExecutionBase(BaseModule):
    """代码执行系统所有模块的根基类"""
    pass


__all__ = [
    "CodeExecutionBase",
]