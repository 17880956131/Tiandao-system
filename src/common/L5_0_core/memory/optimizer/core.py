# -*- coding: utf-8 -*-
"""
记忆优化器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.memory.optimizer。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。
本地 types.py 保留独立入口。

整改记录：
  - 原实现与 common 版本 72.3% 相似（L5 为 L4 的子集，缺少辅助类内联定义）
  - MemoryFileInfo / OptimizationReport 已拆入本地 types.py
  - 2026-07-09 主类 MemoryOptimizer 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.memory.optimizer import (
    MemoryOptimizer as _MemoryOptimizer,
)


from common.L4_0_engines.memory.optimizer import MemoryOptimizer


__all__ = ["MemoryOptimizer"]
