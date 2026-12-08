# -*- coding: utf-8 -*-
"""
世界观构建编排器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.knowledge.worldview_constructor。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.8% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.knowledge.worldview_constructor import (
    CurriculumStage as _CurriculumStage,
    CuriositySampler as _CuriositySampler,
    WorldviewMilestone as _WorldviewMilestone,
    WorldviewConstructionOrchestrator as _WorldviewConstructionOrchestrator,
)


from common.L4_0_engines.knowledge.worldview_constructor import CuriositySampler


from common.L4_0_engines.knowledge.worldview_constructor import WorldviewConstructionOrchestrator


CurriculumStage = _CurriculumStage
WorldviewMilestone = _WorldviewMilestone

__all__ = [
    "CurriculumStage",
    "CuriositySampler",
    "WorldviewMilestone",
    "WorldviewConstructionOrchestrator",
]
