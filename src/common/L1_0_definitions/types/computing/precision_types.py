# -*- coding: utf-8 -*-
"""精度级别类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


from common.L1_0_definitions.types.knowledge_graph.executor_types import PrecisionLevel


__all__ = ["PrecisionLevel"]


# 域前缀别名 — 消除与 knowledge_graph/executor_types 的命名歧义
ComputingPrecisionLevel = PrecisionLevel
