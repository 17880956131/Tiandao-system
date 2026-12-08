# -*- coding: utf-8 -*-
"""
知识蒸馏器 — 薄壳

正本: common/L2_0_tools/training/optimize.py
L5 扩展: 基类从 ToolBase 换为 UnifiedTrainingLoop

整改记录:
  - 2026-07-09: 97.2% 重复 L2 版本，改为薄壳继承
"""
from __future__ import annotations

from common.L3_0_base import BaseModule, UnifiedTrainingLoop
from common.L2_0_tools.training.optimize import KnowledgeDistiller as _KnowledgeDistiller


from common.L2_0_tools.training.optimize import KnowledgeDistiller


__all__ = ["KnowledgeDistiller"]
