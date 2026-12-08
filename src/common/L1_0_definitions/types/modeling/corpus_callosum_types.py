# -*- coding: utf-8 -*-
"""胼胝体半球 — 类型定义（L1 定义层）

从 L4_0_engines.modeling.corpus_callosum.hemisphere 下沉的纯数据类型，包含：
  - HemisphereStatus: 半球状态枚举
"""
from __future__ import annotations

from enum import Enum


class HemisphereStatus(Enum):
    INACTIVE = "inactive"
    ACTIVE = "active"
    SUSPENDED = "suspended"
