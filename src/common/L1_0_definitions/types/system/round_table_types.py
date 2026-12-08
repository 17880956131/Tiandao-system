# -*- coding: utf-8 -*-
"""圆桌席位 — 类型定义（L1 定义层）

从 L5_2_services.round_table.seat 下沉的纯数据类型，包含：
  - SeatStatus: 席位状态枚举
"""
from __future__ import annotations

from enum import Enum


class SeatStatus(Enum):
    INACTIVE = "inactive"
    ACTIVE = "active"
    SUSPENDED = "suspended"
