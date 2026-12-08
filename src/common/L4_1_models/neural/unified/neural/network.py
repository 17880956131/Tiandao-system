# -*- coding: utf-8 -*-
"""
统一神经网络模块
实现多种神经网络类型的统一接口
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple


class UnifiedNeuralLayer(nn.Module):
    """统一神经层"""

    def __init__(self,
                 input_dim: int = 64,
                 output_dim: int = 64,
                 layer_type: str = 'linear',
                 activation: str = 'relu'):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layer_type = layer_type
        self.activation_name = activation

        # 创建层
        if layer_type == 'linear':
            self.layer = nn.Linear(input_dim, output_dim)
        elif layer_type == 'conv1d':
            self.layer = nn.Conv1d(input_dim, output_dim,
                                   kernel_size=3, padding=1)
        elif layer_type == 'conv2d':
            self.layer = nn.Conv2d(input_dim, output_dim,
                                   kernel_size=3, padding=1)
        elif layer_type == 'lstm':
            self.layer = nn.LSTM(input_dim, output_dim, batch_first=True)
        else:
            self.layer = nn.Linear(input_dim, output_dim)

        # 激活函数
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            self.activation = nn.Identity()

    def grow_output_dim(self, new_output_dim: int) -> dict:
        """[P213-R4] SIOF 增长：扩展输出维度。

        安全策略：只增不减；旧维度权重逐元素保留，新维度零初始化。
        支持 linear/conv1d/conv2d；lstm 维度增长复杂，返回 noop 待专项。
        """
        if new_output_dim <= self.output_dim:
            return {"status": "noop", "old": self.output_dim, "new": self.output_dim}
        import torch.nn as nn
        old = self.output_dim
        lt = self.layer_type
        if lt == 'lstm':
            return {"status": "noop", "old": old, "new": old, "reason": "lstm 增长待专项"}
        if lt == 'linear':
            new_layer = nn.Linear(self.input_dim, new_output_dim)
            with torch.no_grad():
                new_layer.weight[:old] = self.layer.weight.data
                new_layer.bias[:old] = self.layer.bias.data
        elif lt == 'conv1d':
            new_layer = nn.Conv1d(self.input_dim, new_output_dim,
                                  kernel_size=self.layer.kernel_size[0],
                                  padding=self.layer.padding[0],
                                  stride=self.layer.stride[0])
            with torch.no_grad():
                new_layer.weight[:old] = self.layer.weight.data
                new_layer.bias[:old] = self.layer.bias.data
        elif lt == 'conv2d':
            new_layer = nn.Conv2d(self.input_dim, new_output_dim,
                                  kernel_size=self.layer.kernel_size,
                                  padding=self.layer.padding,
                                  stride=self.layer.stride)
            with torch.no_grad():
                new_layer.weight[:old] = self.layer.weight.data
                new_layer.bias[:old] = self.layer.bias.data
        else:
            return {"status": "noop", "old": old, "new": old, "reason": "未知层类型"}
        # 新维度零初始化（sigmoid/tanh 饱和区不干扰）
        with torch.no_grad():
            if hasattr(new_layer, 'weight'):
                nn.init.zeros_(new_layer.weight[old:])
            if hasattr(new_layer, 'bias') and new_layer.bias is not None:
                nn.init.zeros_(new_layer.bias[old:])
        self.layer = new_layer
        self.output_dim = new_output_dim
        self._param_version = getattr(self, '_param_version', 0) + 1
        return {"status": "grown", "old": old, "new": new_output_dim}

    def get_param_version(self) -> int:
        """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
        return int(getattr(self, "_param_version", 0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
            info: 信息字典
        """
        if self.layer_type == 'lstm':
            output, (hidden, cell) = self.layer(x)
            info = {
                'hidden_state': hidden,
                'cell_state': cell
            }
        else:
            output = self.layer(x)
            info = {}

        output = self.activation(output)
        return output, info


from common.L4_1_models.neural.unified_neural_network import UnifiedNeuralNetwork


class DynamicArchitecture(nn.Module):
    """动态架构"""

    def __init__(self,
                 max_layers: int = 10,
                 max_dim: int = 1024):
        super().__init__()

        self.max_layers = max_layers
        self.max_dim = max_dim

        # 动态层
        self.dynamic_layers = nn.ModuleList([
            nn.Linear(max_dim, max_dim) for _ in range(max_layers)
        ])

        # 门控网络
        self.gate_network = nn.Sequential(
            nn.Linear(max_dim, max_layers),
            nn.Softmax(dim=-1)
        )

        # 输入输出投影
        self.input_proj = None
        self.output_proj = None

    def setup_dims(self, input_dim: int, output_dim: int):
        """
        设置维度

        Args:
            input_dim: 输入维度
            output_dim: 输出维度
        """
        self.input_proj = nn.Linear(input_dim, self.max_dim)
        self.output_proj = nn.Linear(self.max_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            results: 结果字典
        """
        if self.input_proj is None or self.output_proj is None:
            raise ValueError("Please call setup_dims first")

        # 输入投影
        h = self.input_proj(x)

        # 计算门控
        gates = self.gate_network(h)

        # 动态计算
        layer_outputs = []
        for i, layer in enumerate(self.dynamic_layers):
            h = F.relu(layer(h))
            layer_outputs.append(h)

        # 加权聚合
        weighted_output = sum(
            gates[:, i:i+1] * out for i, out in enumerate(layer_outputs))

        # 输出投影
        output = self.output_proj(weighted_output)

        return {
            'output': output,
            'gates': gates,
            'layer_outputs': layer_outputs
        }


def create_unified_network(input_dim: int,
                           hidden_dims: List[int],
                           output_dim: int) -> UnifiedNeuralNetwork:
    """创建统一神经网络"""
    return UnifiedNeuralNetwork(input_dim, hidden_dims, output_dim)


if __name__ == "__main__":
    # 创建网络
    network = create_unified_network(10, [64, 32], 10)

    # 测试
    x = torch.randn(32, 10)
    results = network(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {results['output'].shape}")
    print("统一神经网络创建成功!")
