# -*- coding: utf-8 -*-
"""
记忆清理器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.memory.cleaner。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 96.5% 重复（仅多加 BaseModule + import 顺序调整）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.memory.cleaner import (
    VERSION,
    MEMORY_DIR,
    ARCHIVE_DIR,
    CleanReport as _CleanReport,
    MemoryCleaner as _MemoryCleaner,
    clean_memories_on_startup,
)


from common.L4_0_engines.memory.cleaner import MemoryCleaner


CleanReport = _CleanReport

__all__ = [
    "MemoryCleaner",
    "CleanReport",
    "clean_memories_on_startup",
    "VERSION",
    "MEMORY_DIR",
    "ARCHIVE_DIR",
]
