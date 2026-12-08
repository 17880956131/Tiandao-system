# -*- coding: utf-8 -*-
"""集成决策层类型定义 — re-export 桥接

类型已下沉到 L1_0_definitions.types.decision_types 和 event_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from __future__ import annotations

from common.L1_0_definitions.types.decision_types import DecisionResult
from common.L1_0_definitions.types.event_types import PerformanceMetrics

__all__ = ["DecisionResult", "PerformanceMetrics"]
