# -*- coding: utf-8 -*-
"""马尾滤波器 — 类型定义（L1 定义层）

从 L4_0_engines.desktop.task_builder.ponytail.filter 下沉的纯数据类型，包含：
  - PonytailIntensity: 马尾强度枚举
"""
from __future__ import annotations

from enum import Enum


class PonytailIntensity(Enum):
    OFF = "off"
    LITE = "lite"
    FULL = "full"
    ULTRA = "ultra"
