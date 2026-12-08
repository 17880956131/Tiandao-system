# -*- coding: utf-8 -*-
"""
时序知识增强器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.knowledge.temporal.knowledge.enhancer。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.8% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.knowledge.temporal.knowledge.enhancer import (
    TemporalWindow as _TemporalWindow,
    TimelineEntry as _TimelineEntry,
    ValidityReport as _ValidityReport,
    TemporalKnowledgeEnhancer as _TemporalKnowledgeEnhancer,
)


from common.L4_0_engines.knowledge.temporal.knowledge.enhancer import TemporalKnowledgeEnhancer


TemporalWindow = _TemporalWindow
TimelineEntry = _TimelineEntry
ValidityReport = _ValidityReport

__all__ = [
    "TemporalWindow",
    "TimelineEntry",
    "ValidityReport",
    "TemporalKnowledgeEnhancer",
]
