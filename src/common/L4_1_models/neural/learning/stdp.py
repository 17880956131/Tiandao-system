# -*- coding: utf-8 -*-
# DEPRECATED: 本文件中的 STDPLearningRule/STDPLayer/STDPNetwork 未继承 BasePlasticityRule 基类，
# 与 common.L4_1_models.snn.spike.processing.STDP / BasePlasticityRule 形成 5 个 STDP 类概念变体膨胀。
# 优化决策：SNN 接线图优化（STDP 多份重复）
# 保留原因：向后兼容；新代码请使用 `from common.L3_0_base import BasePlasticityRule` 并继承实现。
# 计划删除时间：v5.0.0 之后评估移除（迁移到 snn/variants/stdp/ 沉积结构）
"""
STDP学习模块
实现脉冲时序依赖可塑性学习规则
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple


class STDPLearningRule(nn.Module):
    """STDP学习规则"""

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 tau_pre: float = 20.0,
                 tau_post: float = 20.0,
                 a_plus: float = 0.01,
                 a_minus: float = 0.012):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.a_plus = a_plus
        self.a_minus = a_minus

        # 权重
        self.weights = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)

        # 突触痕迹
        self.register_buffer('pre_trace', torch.zeros(input_dim))
        self.register_buffer('post_trace', torch.zeros(output_dim))

    def update_traces(self,
                      pre_spikes: torch.Tensor,
                      post_spikes: torch.Tensor,
                      dt: float = 1.0):
        """
        更新突触痕迹

        Args:
            pre_spikes: 前突触脉冲
            post_spikes: 后突触脉冲
            dt: 时间步长
        """
        # 更新前突触痕迹
        decay_pre = math.exp(-dt / self.tau_pre)
        self.pre_trace = self.pre_trace * decay_pre
        self.pre_trace = self.pre_trace + pre_spikes.float()

        # 更新后突触痕迹
        decay_post = math.exp(-dt / self.tau_post)
        self.post_trace = self.post_trace * decay_post
        self.post_trace = self.post_trace + post_spikes.float()

    def update_weights(self,
                       pre_spikes: torch.Tensor,
                       post_spikes: torch.Tensor):
        """
        更新权重

        Args:
            pre_spikes: 前突触脉冲
            post_spikes: 后突触脉冲
        """
        batch_size = pre_spikes.shape[0]

        # 计算权重更新
        for b in range(batch_size):
            # 前突触脉冲时间
            pre_spike_time = (pre_spikes[b] > 0).float()
            # 后突触脉冲时间
            post_spike_time = (post_spikes[b] > 0).float()

            # LTP: 前突触先于后突触
            ltp = self.a_plus * torch.ger(post_spike_time, self.pre_trace)
            # LTD: 后突触先于前突触
            ltd = -self.a_minus * torch.ger(self.post_trace, pre_spike_time)

            # 更新权重
            self.weights.data = self.weights.data + (ltp + ltd) * 0.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 输出张量
        """
        return F.linear(x, self.weights)


class STDPLayer(nn.Module):
    """STDP层"""

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 threshold: float = 1.0):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.threshold = threshold

        # 权重
        self.weights = nn.Parameter(torch.randn(output_dim, input_dim) * 0.1)

        # STDP学习规则
        self.stdp = STDPLearningRule(input_dim, output_dim)

        # 膜电位
        self.register_buffer('membrane_potential', torch.zeros(output_dim))

    def forward(self, x: torch.Tensor, learn: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入张量
            learn: 是否学习

        Returns:
            output: 输出张量
            spikes: 脉冲张量
        """
        batch_size = x.shape[0]
        all_spikes = []
        all_outputs = []

        for b in range(batch_size):
            # 前向传播
            current = F.linear(x[b], self.weights)
            self.membrane_potential = self.membrane_potential * 0.9 + current

            # 产生脉冲
            spikes = (self.membrane_potential > self.threshold).float()
            all_spikes.append(spikes)

            # 重置膜电位
            self.membrane_potential = self.membrane_potential * (1 - spikes)

            # STP学习
            if learn:
                self.stdp.update_traces(x[b], spikes)
                self.stdp.update_weights(x[b], spikes)

            all_outputs.append(current)

        return torch.stack(all_outputs), torch.stack(all_spikes)


class STDPNetwork(nn.Module):
    """STDP网络"""

    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int],
                 output_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        # 构建层
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(STDPLayer(prev_dim, hidden_dim))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, learn: bool = True) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量
            learn: 是否学习

        Returns:
            output: 输出张量
        """
        current_input = x

        for layer in self.layers:
            if isinstance(layer, STDPLayer):
                _, current_input = layer(current_input, learn)
            else:
                current_input = layer(current_input)

        return current_input


def create_stdp_network(input_dim: int,
                        hidden_dims: List[int],
                        output_dim: int) -> STDPNetwork:
    """创建STDP网络"""
    return STDPNetwork(input_dim, hidden_dims, output_dim)


if __name__ == "__main__":
    # 创建网络
    network = create_stdp_network(10, [64, 32], 10)

    # 测试
    x = torch.randn(32, 10)
    output = network(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print("STDP网络创建成功!")
