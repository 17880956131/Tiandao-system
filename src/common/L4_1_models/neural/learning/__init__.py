# -*- coding: utf-8 -*-
"""
neural.learning — 学习规则

包含 STDP 学习规则和知识蒸馏模块。
"""

from .stdp import (
    STDPLearningRule,
    STDPLayer,
    STDPNetwork,
    create_stdp_network,
)
from .distillation import (
    DistillationReceiver,
    NeuralKnowledgeDistiller,
    SymbolicNeuralAdapter,
    BidirectionalDistillationPipeline,
    NeuralSymbolicDualModel,
    create_distillation_system,
)

__all__ = [
    'STDPLearningRule',
    'STDPLayer',
    'STDPNetwork',
    'create_stdp_network',
    'DistillationReceiver',
    'NeuralKnowledgeDistiller',
    'SymbolicNeuralAdapter',
    'BidirectionalDistillationPipeline',
    'NeuralSymbolicDualModel',
    'create_distillation_system',
]
