# -*- coding: utf-8 -*-
"""
Base Neural Layer & Network 基类

定义神经网络通用模式：
- BaseNeuralLayer: 单层神经网络（输入/输出维度 + 层类型 + 激活函数）
- BaseNeuralNetwork: 多层神经网络（层组合 + 统一前向传播）

支持 layer_type: linear, conv1d, conv2d, lstm
支持 activation: relu, sigmoid, tanh, gelu, identity
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# 常见的层类型
class NeuralLayerType:
    LINEAR = "linear"
    CONV1D = "conv1d"
    CONV2D = "conv2d"
    LSTM = "lstm"
    ATTENTION = "attention"


# 常见的激活函数
class ActivationType:
    RELU = "relu"
    SIGMOID = "sigmoid"
    TANH = "tanh"
    GELU = "gelu"
    IDENTITY = "identity"
    LEAKY_RELU = "leaky_relu"
    ELU = "elu"


def _get_activation(name: str) -> nn.Module:
    """获取激活函数"""
    activations = {
        ActivationType.RELU: nn.ReLU,
        ActivationType.SIGMOID: nn.Sigmoid,
        ActivationType.TANH: nn.Tanh,
        ActivationType.GELU: nn.GELU,
        ActivationType.IDENTITY: nn.Identity,
        ActivationType.LEAKY_RELU: nn.LeakyReLU,
        ActivationType.ELU: nn.ELU,
    }
    return activations.get(name, nn.Identity)()


class BaseNeuralLayer(nn.Module):
    """
    神经网络层基类

    支持 linear, conv1d, conv2d, lstm 层类型，
    以及 relu, sigmoid, tanh, gelu 激活函数。

    属性:
        input_dim: 输入维度
        output_dim: 输出维度
        layer_type: 层类型
        activation_name: 激活函数名称
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        layer_type: str = NeuralLayerType.LINEAR,
        activation: str = ActivationType.RELU,
        name: str = "BaseNeuralLayer",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layer_type = layer_type
        self.activation_name = activation

        # 创建层
        self._create_layer()

        # 创建激活函数
        self.activation = _get_activation(activation)

    def _create_layer(self) -> None:
        """创建神经网络层"""
        if self.layer_type == NeuralLayerType.LINEAR:
            self.layer = nn.Linear(self.input_dim, self.output_dim)
        elif self.layer_type == NeuralLayerType.CONV1D:
            self.layer = nn.Conv1d(self.input_dim, self.output_dim, kernel_size=3, padding=1)
        elif self.layer_type == NeuralLayerType.CONV2D:
            self.layer = nn.Conv2d(self.input_dim, self.output_dim, kernel_size=3, padding=1)
        elif self.layer_type == NeuralLayerType.LSTM:
            self.layer = nn.LSTM(self.input_dim, self.output_dim, batch_first=True)
        else:
            # 默认线性层
            self.layer = nn.Linear(self.input_dim, self.output_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            (output, info): 输出张量 + 附加信息字典
        """
        if self.layer_type == NeuralLayerType.LSTM:
            output, (hidden, cell) = self.layer(x)
            info = {
                "hidden_state": hidden,
                "cell_state": cell,
            }
        else:
            output = self.layer(x)
            info = {}

        output = self.activation(output)
        return output, info

    def get_config(self) -> Dict[str, Any]:
        """获取配置"""
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "layer_type": self.layer_type,
            "activation": self.activation_name,
        }


class BaseNeuralNetwork(nn.Module):
    """
    神经网络基类

    由多个 BaseNeuralLayer 组成的网络，
    支持多层堆叠和不同的层类型组合。

    属性:
        input_dim: 输入维度
        hidden_dims: 隐藏层维度列表
        output_dim: 输出维度
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        layer_types: Optional[List[str]] = None,
        activations: Optional[List[str]] = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        # 默认层类型和激活函数
        if layer_types is None:
            layer_types = [NeuralLayerType.LINEAR] * len(hidden_dims)
        if activations is None:
            activations = [ActivationType.RELU] * len(hidden_dims)

        self.layer_types = layer_types
        self.activations = activations

        # 构建层
        self.layers = self._build_layers(input_dim, hidden_dims, output_dim, layer_types, activations)

    def _build_layers(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        layer_types: List[str],
        activations: List[str],
    ) -> nn.ModuleList:
        """构建网络层"""
        layers = []
        prev_dim = input_dim

        for hidden_dim, lt, act in zip(hidden_dims, layer_types, activations):
            layers.append(
                BaseNeuralLayer(prev_dim, hidden_dim, layer_type=lt, activation=act)
            )
            prev_dim = hidden_dim

        # 输出层
        layers.append(
            BaseNeuralLayer(prev_dim, output_dim, layer_type=NeuralLayerType.LINEAR, activation=ActivationType.IDENTITY)
        )

        return nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            {
                "output": 输出张量,
                "layer_outputs": 每层的输出列表,
                "layer_info": 每层的附加信息
            }
        """
        layer_outputs = []
        layer_info = []

        for i, layer in enumerate(self.layers):
            x, info = layer(x)
            layer_outputs.append(x)
            layer_info.append(info)

        return {
            "output": x,
            "layer_outputs": layer_outputs,
            "layer_info": layer_info,
        }

    def get_layer_count(self) -> int:
        """获取层数"""
        return len(self.layers)

    def get_config(self) -> Dict[str, Any]:
        """获取配置"""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "output_dim": self.output_dim,
            "layer_types": self.layer_types,
            "activations": self.activations,
            "layer_count": len(self.layers),
        }


class BaseNumpyLayer:
    """NumPy 神经层基类 -- 双轨统一抽象

    提供与 PyTorch BaseNeuralLayer 一致的接口，
    使 NumPy 实现可与 PyTorch 实现在统一训练循环中混合使用。

    子类只需实现: forward(), get_params(), set_params()
    """

    def forward(self, x):
        raise NotImplementedError

    def get_params(self):
        raise NotImplementedError

    def set_params(self, params):
        raise NotImplementedError

    @property
    def is_numpy_layer(self):
        return True

    @property
    def is_torch_layer(self):
        return False
