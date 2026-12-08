# -*- coding: utf-8 -*-
"""参数覆盖引擎 — 类型定义（L1 定义层）

从 L4_0_engines.modeling.parameters.overlay.engine 下沉的纯数据类型，包含：
  - OverlayScale: 覆盖范围枚举
"""
from __future__ import annotations

from enum import Enum


class OverlayScale(Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"
