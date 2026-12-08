# -*- coding: utf-8 -*-
"""共享颜色类型 — 消除 vision↔world 循环导入

L1 层共享类型，避免同层模块间循环导入。
"""


class ColorSpace:
    """颜色空间枚举"""
    RGB = "RGB"
    HSV = "HSV"
    LAB = "LAB"
    GRAY = "GRAY"


__all__ = ["ColorSpace"]