# -*- coding: utf-8 -*-
"""
动态拓扑配置加载器 — 薄壳

正本: common/L1_0_definitions/config/dynamic/topology/config.py
L5 扩展: 添加 DynamicTopologyBase (BaseModule) 生命周期

整改记录:
  - 2026-07-09: 99.4% 重复 L1 版本，改为薄壳继承
"""
from common.L1_0_definitions.config.dynamic.topology.config import (
    ConfigLoader as _ConfigLoader,
    DAGBuilder as _DAGBuilder,
    TopoSorter as _TopoSorter,
)
from .base import DynamicTopologyBase


from common.L1_0_definitions.config.dynamic.topology.config import L1TopologyConfigLoader


from common.L1_0_definitions.config.dynamic.topology.config import DAGBuilder


from common.L1_0_definitions.config.dynamic.topology.config import TopoSorter


__all__ = [
    "DAGBuilder",
    "TopoSorter",
]
