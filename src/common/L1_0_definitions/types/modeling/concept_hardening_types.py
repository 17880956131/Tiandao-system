# -*- coding: utf-8 -*-
"""概念硬化 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.concept.hardening 下沉的纯数据类型，包含：
  - HardeningLevel: 硬化级别枚举
"""
from __future__ import annotations

from enum import Enum


class HardeningLevel(Enum):
    VOLATILE = "volatile"
    STABILIZING = "stabilizing"
    HARDENED = "hardened"
    DECAYING = "decaying"
