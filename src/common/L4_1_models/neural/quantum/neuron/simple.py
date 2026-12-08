# -*- coding: utf-8 -*-
"""
简化版量子神经元模块
实现轻量级量子启发的神经元
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SimpleQuantumNeuron(nn.Module):
    """简化量子神经元"""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # 简化的量子参数
        self.phase = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)
        self.amplitude = nn.Parameter(torch.ones(output_dim, input_dim) * 0.5)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        # 简化的量子计算
        cos_phase = torch.cos(self.phase)
        sin_phase = torch.sin(self.phase)

        real_part = self.amplitude * cos_phase
        imag_part = self.amplitude * sin_phase

        real_out = F.linear(x, real_part, self.bias)
        imag_out = F.linear(x, imag_part)

        output = torch.sqrt(real_out ** 2 + imag_out ** 2)

        return output


class SimpleQuantumLayer(nn.Module):
    """简化量子层"""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.neuron = SimpleQuantumNeuron(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        output = self.neuron(x)
        output = self.norm(output)
        return F.relu(output)


class SimpleQuantumNetwork(nn.Module):
    """简化量子神经网络"""

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int],
                 output_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        # 构建网络
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(SimpleQuantumLayer(prev_dim, hidden_dim))
            prev_dim = hidden_dim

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


def create_simple_quantum_network(input_dim: int,
                                  hidden_dims: List[int],
                                  output_dim: int) -> SimpleQuantumNetwork:
    """创建简化量子神经网络"""
    return SimpleQuantumNetwork(input_dim, hidden_dims, output_dim)


if __name__ == "__main__":
    # 创建简化量子神经网络
    network = create_simple_quantum_network(10, [64, 32], 10)

    # 测试
    x = torch.randn(32, 10)
    output = network(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print("简化量子神经网络创建成功!")
