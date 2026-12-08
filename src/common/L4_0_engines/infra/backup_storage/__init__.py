# -*- coding: utf-8 -*-
"""备份模块 — ShardedWeightStore 已废弃，使用 WeightSharder"""

# ShardedWeightStore 已废弃 → 使用 WeightSharder
# 保留 import 路径向后兼容，但不再推荐使用
from common.L2_0_tools.modeling.weights.sharded.store import (
    ShardedWeightStore, demo_sharded_store,
)

__all__ = [
    "ShardedWeightStore",
    "demo_sharded_store",
]
