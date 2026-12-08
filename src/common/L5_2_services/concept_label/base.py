# -*- coding: utf-8 -*-
"""Concept Label 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下

包含:
  - ConceptLabelBase: 概念标签系统所有模块的根基类
  - ChineseLabelLearner: 中文标签交互学习器
  - ConceptLabelRegistry: 多语种概念标签注册表
"""
from __future__ import annotations

from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional


class ConceptLabelBase(BaseModule):
    """概念标签系统所有模块的根基类"""
    pass


__all__ = [
    "ConceptLabelBase",
]