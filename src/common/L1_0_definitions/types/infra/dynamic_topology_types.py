# -*- coding: utf-8 -*-
"""动态拓扑节点 — 类型定义（L1 定义层）

从 L4_0_engines.infra.topology.dynamic.topology.nodes 下沉的纯数据类型，包含：
  - AdaptiveDecision: 自适应调度决策常量
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdaptiveDecision:
    SKIP = "skip"
    DEMOTE = "demote"
    NORMAL = "normal"
    PROMOTE = "promote"
