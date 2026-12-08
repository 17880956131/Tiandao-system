# -*- coding: utf-8 -*-
"""
量子神经元模块
实现量子启发的神经元和神经网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class QuantumNeuron(nn.Module):
    """量子神经元"""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # 量子相位参数
        self.phase = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)

        # 量子振幅参数
        self.amplitude = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)

        # 偏置
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        # 量子干涉计算
        phase_factor = torch.exp(1j * self.phase)
        weighted_amp = self.amplitude * phase_factor

        # 复数计算
        x_complex = x.to(torch.complex64)
        output_complex = torch.matmul(x_complex, weighted_amp.t())

        # 取模平方作为输出
        output_mag = torch.abs(output_complex) ** 2
        output = output_mag + self.bias.unsqueeze(0)

        return output


class QuantumLayer(nn.Module):
    """量子层"""

    def __init__(self, input_dim: int, hidden_dim: int, num_qubits: int = 4):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_qubits = num_qubits

        # 量子神经元
        self.neurons = nn.ModuleList([
            QuantumNeuron(input_dim, hidden_dim)
            for _ in range(num_qubits)
        ])

        # 测量层
        self.measurement = nn.Linear(hidden_dim * num_qubits, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        # 通过所有量子神经元
        neuron_outputs = []
        for neuron in self.neurons:
            neuron_outputs.append(neuron(x))

        # 拼接
        concatenated = torch.cat(neuron_outputs, dim=1)

        # 测量
        output = self.measurement(concatenated)

        return output


class QuantumNeuralNetwork(nn.Module):
    """量子神经网络"""

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int],
                 output_dim: int,
                 num_qubits_per_layer: int = 4):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        # 构建网络
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(QuantumLayer(
                prev_dim, hidden_dim, num_qubits_per_layer))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        return self.network(x)


class PhaseEncoding(nn.Module):
    """相位编码"""

    def __init__(self, input_dim: int, encoding_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.encoding_dim = encoding_dim

        # 相位参数
        self.phase_params = nn.Parameter(torch.randn(encoding_dim, input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            encoded: 编码后的张量
        """
        # 相位编码
        phase = torch.matmul(x, self.phase_params.t())
        encoded = torch.cos(phase) + 1j * torch.sin(phase)

        return encoded


class QuantumInspiredNeuron(nn.Module):
    """量子启发神经元"""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # 权重
        self.weights = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)
        self.bias = nn.Parameter(torch.zeros(output_dim))

        # 量子启发参数
        self.quantum_phase = nn.Parameter(
            torch.randn(output_dim, input_dim) * 0.1)
        self.quantum_amp = nn.Parameter(
            torch.ones(output_dim, input_dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        # 标准线性变换
        linear_out = F.linear(x, self.weights, self.bias)

        # 量子启发变换
        phase_factor = torch.cos(self.quantum_phase)
        quantum_weights = self.quantum_amp * phase_factor
        quantum_out = F.linear(x, quantum_weights)

        # 混合输出
        output = linear_out + quantum_out * 0.1

        return output


def create_quantum_network(input_dim: int,
                           hidden_dims: List[int],
                           output_dim: int) -> QuantumNeuralNetwork:
    """创建量子神经网络"""
    return QuantumNeuralNetwork(input_dim, hidden_dims, output_dim)


if __name__ == "__main__":
    # 创建量子神经网络
    network = create_quantum_network(10, [64, 32], 10)

    # 测试
    x = torch.randn(32, 10)
    output = network(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print("量子神经网络创建成功!")
