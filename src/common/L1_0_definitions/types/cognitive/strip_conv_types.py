# -*- coding: utf-8 -*-
"""Strip 卷积层 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.strip.conv.layer 下沉的纯数据类型，包含：
  - StripSize: Strip 尺寸枚举
"""
from __future__ import annotations

from enum import Enum


class StripSize(Enum):
    XS = 7
    SM = 11
    MD = 17
    LG = 23
    XL = 31
    XXL = 41
    HUGE = 51
