# -*- coding: utf-8 -*-
"""
递归安全守护器 — 薄壳重导出

正本: common/L4_0_engines/safety/recursive/safety/guard.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 99.1% 重复 L4 版本，改为重导出
"""
from common.L4_0_engines.safety.recursive.safety.guard import (
    GuardState,
    GuardCheckResult,
    RecursiveSafetyGuard,
)

__all__ = [
    "GuardState",
    "GuardCheckResult",
    "RecursiveSafetyGuard",
]
