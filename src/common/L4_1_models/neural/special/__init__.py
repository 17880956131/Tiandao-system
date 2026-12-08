# -*- coding: utf-8 -*-
"""
neural.special — 特殊模型

包含量子神经元、苹果识别模型、运动皮层等特殊用途模型。
"""

from .quantum_neuron import (
    QuantumNeuron,
    QuantumLayer,
    QuantumNeuralNetwork,
    PhaseEncoding,
    QuantumInspiredNeuron,
    create_quantum_network,
)
from .apple_recognition import AppleRecognitionModel, create_apple_recognition_model
from .motor_cortex import (
    MotorCortex,
    ActionExecutor,
    MotorMode,
    MotorCommand,
    create_motor_system,
)

__all__ = [
    'QuantumNeuron',
    'QuantumLayer',
    'QuantumNeuralNetwork',
    'PhaseEncoding',
    'QuantumInspiredNeuron',
    'create_quantum_network',
    'AppleRecognitionModel',
    'create_apple_recognition_model',
    'MotorCortex',
    'ActionExecutor',
    'MotorMode',
    'MotorCommand',
    'create_motor_system',
]
