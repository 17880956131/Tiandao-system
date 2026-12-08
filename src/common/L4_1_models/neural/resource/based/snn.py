# -*- coding: utf-8 -*-
"""
基于资源的脉冲神经网络模块
实现资源受限的脉冲神经网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# DEPRECATED: LIFNeuron 类未继承 BaseLIFNeuron 基类，与 4 份 LIF 实现形成概念变体膨胀。
# 优化决策：SNN 接线图优化（LIF 神经元至少4份 — 前三个核心逻辑相同）
# 新代码请使用 `from common.L3_0_base import BaseLIFNeuron` 并继承实现 forward() 方法。
# 计划删除时间：v5.0.0 之后评估移除（ResourceBasedSNN/ResourceConstrainedLayer 保留，仅 LIFNeuron 替换）
from common.L4_1_models.snn.component_set.variants.lif_neurons import LIFNeuron


class ResourceConstrainedLayer(nn.Module):
    """资源受限层"""

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 max_active: int = None):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_active = max_active if max_active is not None else output_dim // 2

        # 权重
        self.weights = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)
        self.bias = nn.Parameter(torch.zeros(output_dim))

        # 资源分配掩码
        self.register_buffer('resource_mask', torch.ones(output_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
            active_neurons: 活跃神经元
        """
        # 计算激活
        output = F.linear(x, self.weights, self.bias)

        # 应用资源掩码
        output = output * self.resource_mask.unsqueeze(0)

        # 只保留前max_active个活跃神经元
        if self.max_active < self.output_dim:
            values, indices = torch.topk(
                torch.abs(output), self.max_active, dim=1)
            threshold = values[:, -1].unsqueeze(1)
            active_neurons = (torch.abs(output) >= threshold).float()
            output = output * active_neurons
        else:
            active_neurons = self.resource_mask.unsqueeze(0).expand_as(output)

        return output, active_neurons

    def update_resources(self, importance: torch.Tensor):
        """
        更新资源分配

        Args:
            importance: 重要性分数
        """
        # 根据重要性更新掩码
        _, top_indices = torch.topk(importance, self.max_active)
        self.resource_mask.zero_()
        self.resource_mask[top_indices] = 1.0


class ResourceBasedSNN(nn.Module):
    """基于资源的脉冲神经网络"""

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int],
                 output_dim: int,
                 max_active_per_layer: Optional[List[int]] = None):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        if max_active_per_layer is None:
            max_active_per_layer = [d // 2 for d in hidden_dims]

        # 构建层
        layers = []
        prev_dim = input_dim
        for hidden_dim, max_active in zip(hidden_dims, max_active_per_layer):
            layers.append(LIFNeuron(prev_dim, hidden_dim))
            prev_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(prev_dim, output_dim))

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, states: Optional[List[torch.Tensor]] = None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        前向传播

        Args:
            x: 输入张量
            states: 状态列表

        Returns:
            output: 输出张量
            new_states: 新的状态列表
        """
        if states is None:
            states = [None] * len(self.layers)

        new_states = []
        current_input = x

        # 通过各层
        for i, layer in enumerate(self.layers):
            if isinstance(layer, LIFNeuron):
                spikes, new_state = layer(current_input, states[i])
                current_input = spikes
                new_states.append(new_state)
            else:
                current_input = layer(current_input)
                new_states.append(None)

        return current_input, new_states


class AdaptiveResourceAllocator(nn.Module):
    """自适应资源分配器"""

    def __init__(self,
                 num_layers: int,
                 total_resources: int):
        super().__init__()

        self.num_layers = num_layers
        self.total_resources = total_resources

        # 资源分配参数
        self.resource_allocation = nn.Parameter(
            torch.ones(num_layers) / num_layers)

    def allocate_resources(self, layer_importances: torch.Tensor) -> torch.Tensor:
        """
        分配资源

        Args:
            layer_importances: 层重要性

        Returns:
            resource_distribution: 资源分布
        """
        # 根据重要性重新分配
        normalized_importance = F.softmax(layer_importances, dim=0)
        self.resource_allocation.data = normalized_importance

        # 计算资源分配
        resources = (self.resource_allocation * self.total_resources).int()

        return resources


def create_resource_snn(input_dim: int,
                        hidden_dims: List[int],
                        output_dim: int) -> ResourceBasedSNN:
    """创建基于资源的脉冲神经网络"""
    return ResourceBasedSNN(input_dim, hidden_dims, output_dim)


if __name__ == "__main__":
    # 创建网络
    network = create_resource_snn(10, [64, 32], 10)

    # 测试
    x = torch.randn(32, 10)
    output, states = network(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print("基于资源的脉冲神经网络创建成功!")
