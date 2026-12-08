# -*- coding: utf-8 -*-
"""动态拓扑 — STDP 动态连接生灭

动态拓扑特点:
  - 基于脉冲时间依赖可塑性 (STDP)
  - 活跃神经元之间倾向于建立连接
  - 不活跃连接会逐渐衰减并消亡
  - 连接密度保持在合理范围

用于液态桥接层:
  - 液态群体内的横向连接
  - 生灭阈值控制连接密度
  - 支持自组织形成功能回路

注: TopologyStats 和 Synapse 类型已迁移到 topology_types.py，此处再导出保持兼容。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

from common.L1_0_definitions.types.research.liquid.topology_types import (
    TopologyStats,
    Synapse,
)


from common.L4_0_engines.research.liquid.topology import DynamicTopology


__all__ = ["TopologyStats", "Synapse", "DynamicTopology"]
