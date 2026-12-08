# -*- coding: utf-8 -*-
"""液态耦合 — 类型定义（L1 定义层）

从 L4_0_engines.research.liquid.coupling 下沉的纯数据类型，包含：
  - CouplingSnapshot: 耦合快照
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class CouplingSnapshot:
    timestamp: float
    coupling_map: Dict[Tuple[str, str], float]
    active_count: int
    total_connections: int
    mean_strength: float
