# -*- coding: utf-8 -*-
"""内省 — 类型定义（L1 定义层）

从 L4_1_models.reasoning.introspection 下沉的纯数据类型，包含：
  - IntrospectionPhase: 内省阶段枚举
"""
from __future__ import annotations

from enum import Enum


class IntrospectionPhase(Enum):
    IDLE = "idle"
    RECALLING = "recalling"
    ANALYZING_VULNERABILITIES = "analyzing_vulnerabilities"
    GENERATING_INSIGHTS = "generating_insights"
    APPLYING_FIXES = "applying_fixes"
    REPORTING = "reporting"
