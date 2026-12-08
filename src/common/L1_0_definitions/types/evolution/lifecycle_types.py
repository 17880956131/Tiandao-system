# -*- coding: utf-8 -*-
"""进化生命周期类型定义 — L1 定义层版本"""
from __future__ import annotations
from enum import Enum


class ParentState(Enum):
    HEALTHY = "healthy"
    SUBOPTIMAL = "suboptimal"
    CRASHED = "crashed"


class OffspringState(Enum):
    TESTING = "testing"
    PASSED = "passed"
    CRASHED = "crashed"


__all__ = ["ParentState", "OffspringState"]
