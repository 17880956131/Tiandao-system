# -*- coding: utf-8 -*-
"""Physical Key Security 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下
"""
from __future__ import annotations

from common.L3_0_base import BaseModule


class PhysicalKeySecurityBase(BaseModule):
    """Physical Key Security 系统所有模块的根基类"""
    pass


__all__ = ["PhysicalKeySecurityBase"]