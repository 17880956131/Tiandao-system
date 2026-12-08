# -*- coding: utf-8 -*-
"""认知化身变形 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.avatar.morph 下沉的纯数据类型，包含：
  - MorphLevel: 变形级别枚举
"""
from __future__ import annotations

from enum import IntEnum


class MorphLevel(IntEnum):
    GEOMETRIC = 0
    ORGANIC = 1
    CREATURE = 2
    HUMANOID = 3
