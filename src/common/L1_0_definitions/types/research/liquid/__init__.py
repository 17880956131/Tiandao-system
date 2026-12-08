# -*- coding: utf-8 -*-
"""Liquid Neural — 液态神经研究模块（L1 纯类型层）

- LiquidTimeConstantNeuron: LTC 神经元
- DynamicTopology: 动态拓扑（STDP 生灭机制）

注: LiquidNeuralBridge 实现已提升到 L4_0_engines.research.liquid.bridge，
    L1 不再反向依赖 L4。如需桥接类请从 L4 导入。
"""
from __future__ import annotations

from ._neuron import (LiquidTimeConstantNeuronL135 as LiquidTimeConstantNeuron,
                      LiquidNeuronPopulationNeuron as LiquidNeuronPopulation)
from ._topology import DynamicTopology

__all__ = [
    "LiquidTimeConstantNeuron",
    "LiquidNeuronPopulation",
    "DynamicTopology",
]
