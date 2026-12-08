# -*- coding: utf-8 -*-
"""统一模型接口定义（向后兼容层）

IModel 及所有领域接口已统一到 foundation.L3_0_base.base_model_interface。
本文件保留兼容性，从 foundation 重导出。
"""

from common.L3_0_base.base.model.interface import (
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
