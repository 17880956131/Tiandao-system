# -*- coding: utf-8 -*-
"""
统一NN模块
简化的统一神经网络接口
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional


class SimpleMLP(nn.Module):
    """简单MLP，含残差连接"""

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int],
                 output_dim: int,
                 dropout: float = 0.0):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout = dropout

        # 构建带残差连接的层
        self.layers = nn.ModuleList()
        self.residual_projs = nn.ModuleList()
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            block = nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                *([nn.Dropout(dropout)] if dropout > 0 else [])
            )
            self.layers.append(block)
            # 维度不匹配时用投影做残差
            if prev_dim != hidden_dim:
                self.residual_projs.append(nn.Linear(prev_dim, hidden_dim))
            else:
                self.residual_projs.append(nn.Identity())
            prev_dim = hidden_dim

        self.output_layer = nn.Linear(prev_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, proj in zip(self.layers, self.residual_projs):
            residual = proj(x)
            x = layer(x) + residual
        return self.output_layer(x)


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self,
                 dim: int,
                 hidden_dim: Optional[int] = None):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = dim

        self.layers = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        residual = x
        out = self.layers(x)
        return F.relu(out + residual)


class ResidualNetwork(nn.Module):
    """残差网络"""

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 num_blocks: int = 3):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_blocks = num_blocks

        # 输入层
        self.input_layer = nn.Linear(input_dim, hidden_dim)

        # 残差块
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_blocks)
        ])

        # 输出层
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            results: 结果字典
        """
        h = self.input_layer(x)
        h = F.relu(h)

        block_outputs = []
        for block in self.blocks:
            h = block(h)
            block_outputs.append(h)

        output = self.output_layer(h)

        return {
            'output': output,
            'block_outputs': block_outputs
        }


class SimpleCNN(nn.Module):
    """简单CNN，含残差连接"""

    def __init__(self,
                 input_channels: int = 1,
                 input_height: int = 28,
                 input_width: int = 28,
                 num_classes: int = 10):
        super().__init__()

        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.num_classes = num_classes

        # 第一个卷积块: 1 -> 16
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, padding=1)
        self.conv1_proj = nn.Conv2d(input_channels, 16, kernel_size=1) if input_channels != 16 else nn.Identity()
        self.pool1 = nn.MaxPool2d(2)

        # 第二个卷积块: 16 -> 32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv2_proj = nn.Conv2d(16, 32, kernel_size=1)  # 通道不匹配，用1x1卷积投影
        self.pool2 = nn.MaxPool2d(2)

        # 计算CNN输出维度
        with torch.no_grad():
            dummy_input = torch.zeros(
                1, input_channels, input_height, input_width)
            x = self.pool1(F.relu(self.conv1(dummy_input)))
            x = self.pool2(F.relu(self.conv2(x)))
            self.flatten_dim = x.shape[1] * x.shape[2] * x.shape[3]

        # 全连接层带残差
        self.fc1 = nn.Linear(self.flatten_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 卷积块1 + 残差
        residual = self.conv1_proj(x)
        x = F.relu(self.conv1(x) + residual)
        x = self.pool1(x)

        # 卷积块2 + 残差
        residual = self.conv2_proj(x)
        x = F.relu(self.conv2(x) + residual)
        x = self.pool2(x)

        x = x.flatten(1)

        # FC层 + 残差 (flatten_dim -> 128 -> num_classes)
        fc1_out = F.relu(self.fc1(x))
        # 如果flatten_dim != 128，无法直接残差，跳过
        x = self.fc2(fc1_out)
        return x


class SimpleRNN(nn.Module):
    """简单RNN"""

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 num_layers: int = 1,
                 rnn_type: str = 'lstm'):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type

        # RNN层
        if rnn_type == 'lstm':
            self.rnn = nn.LSTM(input_dim, hidden_dim,
                               num_layers, batch_first=True)
        elif rnn_type == 'gru':
            self.rnn = nn.GRU(input_dim, hidden_dim,
                              num_layers, batch_first=True)
        else:
            self.rnn = nn.RNN(input_dim, hidden_dim,
                              num_layers, batch_first=True)

        # 输出层
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, h_0: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量
            h_0: 初始隐藏状态

        Returns:
            results: 结果字典
        """
        if self.rnn_type == 'lstm':
            output, (h_n, c_n) = self.rnn(x, h_0)
            last_hidden = h_n[-1]
        else:
            output, h_n = self.rnn(x, h_0)
            last_hidden = h_n[-1]
            c_n = None

        final_output = self.output_layer(last_hidden)

        return {
            'output': final_output,
            'rnn_output': output,
            'hidden_state': h_n,
            'cell_state': c_n
        }


def create_simple_mlp(input_dim: int,
                      hidden_dims: List[int],
                      output_dim: int) -> SimpleMLP:
    """创建简单MLP"""
    return SimpleMLP(input_dim, hidden_dims, output_dim)


def create_residual_network(input_dim: int,
                            hidden_dim: int,
                            output_dim: int) -> ResidualNetwork:
    """创建残差网络"""
    return ResidualNetwork(input_dim, hidden_dim, output_dim)


if __name__ == "__main__":
    # 测试简单MLP
    mlp = create_simple_mlp(10, [64, 32], 10)
    x = torch.randn(32, 10)
    output = mlp(x)
    print(f"MLP输出形状: {output.shape}")

    # 测试残差网络
    resnet = create_residual_network(10, 64, 10)
    results = resnet(x)
    print(f"ResNet输出形状: {results['output'].shape}")

    print("统一NN模块测试完成!")
