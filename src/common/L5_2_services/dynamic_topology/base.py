# -*- coding: utf-8 -*-
"""Dynamic Topology 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下

包含:
  - DynamicTopologyBase: 动态拓扑系统所有模块的根基类
  - ConfigLoader: 配置加载器
  - DAGBuilder: 有向无环图构建器
  - TopoSorter: 拓扑排序器
  - FeedbackCollector: 反馈收集器
  - AdaptiveScheduler: 自适应调度器
"""
from __future__ import annotations

from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional


class DynamicTopologyBase(BaseModule):
    """动态拓扑系统所有模块的根基类"""
    pass


__all__ = [
    "DynamicTopologyBase",
]