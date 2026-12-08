# -*- coding: utf-8 -*-
"""AI 安全约束编排器 — 类型定义（L1 定义层）

从 L4_0_engines.evolution.ai.safety.constraint.orchestrator 下沉的纯数据类型，包含：
  - SafetyAlertLevel: 安全警报级别枚举
"""
from __future__ import annotations

from enum import Enum


class SafetyAlertLevel(Enum):
    NORMAL = "normal"
    ELEVATED = "elevated"
    HIGH = "high"
    CRITICAL = "critical"
    EMERGENCY = "emergency"
