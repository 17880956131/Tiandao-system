# -*- coding: utf-8 -*-
"""
代码执行沙箱 — 薄壳

正本: common/L4_0_engines/infra/code/execution/sandbox.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 97.5% 重复 L4 版本，改为重导出
"""
from __future__ import annotations

from common.L4_0_engines.infra.code.execution.sandbox import (
    SandboxExecution,
    CodeExecutionSandbox,
    IsolationLevel,
    SandboxVerdict,
    SyscallRule,
    ResourceQuota,
    SideEffect,
    SyscallFilter,
    ResourceIsolator,
    SideEffectTracker,
    CodeCapabilityDecay,
)

__all__ = [
    "SandboxExecution",
    "CodeExecutionSandbox",
    "IsolationLevel",
    "SandboxVerdict",
    "SyscallRule",
    "ResourceQuota",
    "SideEffect",
    "SyscallFilter",
    "ResourceIsolator",
    "SideEffectTracker",
    "CodeCapabilityDecay",
]
