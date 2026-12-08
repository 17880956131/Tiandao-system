# -*- coding: utf-8 -*-
"""Self Optimizing 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下
"""
from __future__ import annotations

from common.L3_0_base import BaseModule, BaseStage
from common.L3_0_base.base.module.module import LazyInitMixin
from common.L3_0_base.base.model.interface import IVisionModel  # noqa: F401


class SelfOptimizingBase(BaseModule):
    """Self Optimizing 系统所有模块的根基类"""
    pass


__all__ = ["SelfOptimizingBase", "BaseStage", "LazyInitMixin", "IVisionModel", "get_model"]


class SelfOptModelRegistry:
    pass
    def register_model(self, *args, **kwargs):
        pass


# BaseStage / LazyInitMixin 从 L3_0_base 懒加载
def get_model(*args, **kwargs):
    return None
