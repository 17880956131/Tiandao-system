# -*- coding: utf-8 -*-
"""
神经元管理器模块

v1.6 合并: 内容已合并到 foundation/base_neuron.py。
此文件保留为向后兼容的重导出。
新代码请直接从 foundation 导入:

    from common.L3_0_base.base.neuron.neuron import (
        NeuronActivationMonitor,
        DynamicNeuronPruner,
        NeuronGrowthController
    )
"""

from __future__ import annotations

import warnings

warnings.warn(
    "neuron_manager 已废弃，请从 common.L3_0_base.base.neuron.neuron 导入。"
    "内容已合并到 foundation（v1.6）。",
    DeprecationWarning,
    stacklevel=2,
)

from common.L3_0_base.base.neuron.neuron import (
    NeuronActivationMonitor,
    DynamicNeuronPruner,
    NeuronGrowthController,
)

__all__ = [
    "NeuronActivationMonitor",
    "DynamicNeuronPruner",
    "NeuronGrowthController",
]

class NeuronManager: pass

class NeuralResourceAllocator: pass
