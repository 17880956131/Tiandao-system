# -*- coding: utf-8 -*-
"""
neural.architectures — 网络架构变体

包含 CNN、RNN、GPT、CircuitNN、UnifiedNN 等核心模型架构。
"""

from .cnn import CNN
from .rnn import RNN
from .gpt import GPT, CausalSelfAttention, Block, MultiInputSequential
from .circuit_nn import (
    CircuitNN,
    RecursiveConnectionKernel,
    AttentionGating,
    SelfExtractionMechanism,
    DistillationSender,
    StructuredReasoningOutput,
    create_circuit_nn,
)
from .unified_nn import (
    SimpleMLP,
    ResidualBlock,
    ResidualNetwork,
    SimpleCNN,
    SimpleRNN,
    create_simple_mlp,
    create_residual_network,
)

__all__ = [
    'CNN',
    'RNN',
    'GPT',
    'CausalSelfAttention',
    'Block',
    'MultiInputSequential',
    'CircuitNN',
    'RecursiveConnectionKernel',
    'AttentionGating',
    'SelfExtractionMechanism',
    'DistillationSender',
    'StructuredReasoningOutput',
    'create_circuit_nn',
    'SimpleMLP',
    'ResidualBlock',
    'ResidualNetwork',
    'SimpleCNN',
    'SimpleRNN',
    'create_simple_mlp',
    'create_residual_network',
]
