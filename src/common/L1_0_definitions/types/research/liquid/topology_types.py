# -*- coding: utf-8 -*-
"""液态神经拓扑 — 类型定义（L1 定义层）

从 L4_0_engines.research.liquid.topology 下沉的纯数据类型，包含：
  - Synapse: 突触连接
  - TopologyStats: 拓扑统计
"""
from __future__ import annotations

from dataclasses import dataclass


from common.L4_1_models.snn.component_set.variants.neuron_lifecycle import Synapse


@dataclass
class TopologyStats:
    n_neurons: int
    n_connections: int
    max_connections: int
    density: float
    births: int = 0
    deaths: int = 0
    avg_weight: float = 0.0
    cluster_coefficient: float = 0.0
    step: int = 0
