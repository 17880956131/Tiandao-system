# -*- coding: utf-8 -*-
"""模型接口基类（向后兼容层）

IModel 及所有领域接口已统一到 foundation.L3_0_base.base_model_interface。
本文件保留兼容性，从 foundation 重导出。
"""

from common.L3_0_base import (
    IModel,
    IWorldModel,
    ICognitiveModel,
    INeuralModel,
    ISpikingNeuralNetwork,
    ITransformerModel,
    IVisionModel,
    IAudioModel,
    IMemoryModel,
    IKnowledgeGraph,
)

__all__ = [
    'IModel',
    'IWorldModel',
    'ICognitiveModel',
    'INeuralModel',
    'ISpikingNeuralNetwork',
    'ITransformerModel',
    'IVisionModel',
    'IAudioModel',
    'IMemoryModel',
    'IKnowledgeGraph',
]
