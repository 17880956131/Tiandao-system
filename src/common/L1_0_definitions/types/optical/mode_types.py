# -*- coding: utf-8 -*-
"""光学计算模式类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class OpticalMode(Enum):
    SIMULATION = "simulation"
    HARDWARE = "hardware"


__all__ = ["OpticalMode"]
