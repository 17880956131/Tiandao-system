# -*- coding: utf-8 -*-
"""DEPRECATED: 本文件为薄壳重导出，实际逻辑已下沉到 L3 基类层。

- DemandSource / DemandPriority / Demand / DemandScheduler / SimulatedPerception
  → common.L3_0_base.models_cognitive.emergent.system
- ConsciousCognitiveMatrix（概念命名变体）
  → common.L4_1_models.matrix.core.CognitiveMatrixCore

新代码请直接使用上述基类路径。保留此文件仅为向后兼容，禁止新增使用。
整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
from common.L3_0_base.models_cognitive.emergent.system import (
    DemandSource,
    DemandPriority,
    Demand,
    DemandScheduler,
    SimulatedPerception,
)
from common.L4_1_models.matrix.core import ConsciousCognitiveMatrix

__all__ = [
    'DemandSource',
    'DemandPriority',
    'Demand',
    'DemandScheduler',
    'SimulatedPerception',
    'ConsciousCognitiveMatrix',
]
