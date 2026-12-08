# -*- coding: utf-8 -*-
"""
神经扩展模块 — 重导出真实实现

从 neuron_manager 重新导出 NeuronManager 和相关类。
"""

from common.L4_1_models.neural.neuron_manager import (
    NeuronManager, NeuronGrowthController,
    NeuralResourceAllocator, DynamicNeuronPruner,
)

from types import SimpleNamespace


def get_neural_extensions():
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    sub: quantum_neuron, stdp_rule, apple_model, ensemble — 由独立子模块动态注入。
    """
    return SimpleNamespace(
        neuron_manager=NeuronManager,
        growth_controller=NeuronGrowthController,
        quantum_neuron=None,    # 由量子神经元模块动态注入
        stdp_rule=None,         # 由 STDP 学习模块动态注入
        apple_model=None,       # 由 Apple CoreML/NPU 模块动态注入
        ensemble=None,          # 由集成模块动态注入
    )


__all__ = [
    "NeuronManager", "NeuronGrowthController",
    "NeuralResourceAllocator", "DynamicNeuronPruner",
    "get_neural_extensions",
]
