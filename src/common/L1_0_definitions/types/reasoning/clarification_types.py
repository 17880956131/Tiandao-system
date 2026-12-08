# -*- coding: utf-8 -*-
"""澄清策略 — 类型定义（L1 定义层）

从 L4_1_models.reasoning.clarification_strategy 下沉的纯数据类型，包含：
  - ClarificationType: 澄清类型枚举
"""
from __future__ import annotations

from enum import Enum


class ClarificationType(Enum):
    CONFIRM = "confirm"
    SELECT = "select"
    COMPLETE = "complete"
    REPHRASE = "rephrase"
