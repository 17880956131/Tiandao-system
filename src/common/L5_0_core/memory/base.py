# -*- coding: utf-8 -*-
"""Memory 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下
"""
from __future__ import annotations

from common.L3_0_base import BaseModule


class MemoryBase(BaseModule):
    """Memory 系统所有模块的根基类"""
    pass


__all__ = ["MemoryBase"]
