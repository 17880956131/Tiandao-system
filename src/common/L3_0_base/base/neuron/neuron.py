# -*- coding: utf-8 -*-
"""
Base Neuron 基类

定义神经元通用模式：
- NeuronActivationMonitor: 神经元激活监控器
- BaseNeuron: 神经元基类（包含激活监控 + 动态剪枝 + 生长控制）

用于 SNN、量子神经元、液态神经元等各类神经元实现。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuronActivationMonitor(nn.Module):
    """
    神经元激活监控器

    记录神经元激活历史，计算重要性分数。
    """

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        self.activation_history: List[torch.Tensor] = []
        self.importance_scores: Optional[np.ndarray] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播并记录激活

        Args:
            x: 输入张量

        Returns:
            output: 层输出
        """
        output = self.layer(x)
        # detach 并移到 CPU 以节省 GPU 内存
        self.activation_history.append(output.detach().cpu())
        # 限制历史长度防止内存膨胀
        if len(self.activation_history) > 1000:
            self.activation_history = self.activation_history[-500:]
        return output

    def compute_importance(self) -> Optional[np.ndarray]:
        """
        计算神经元重要性

        重要性 = mean_activation * std_activation

        Returns:
            重要性分数数组
        """
        if not self.activation_history:
            return None

        activations = torch.cat(self.activation_history, dim=0)
        mean_activation = activations.mean(dim=0)
        std_activation = activations.std(dim=0)

        self.importance_scores = (mean_activation * std_activation).numpy()
        return self.importance_scores

    def reset(self) -> None:
        """重置历史"""
        self.activation_history = []
        self.importance_scores = None

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "history_length": len(self.activation_history),
            "has_importance": self.importance_scores is not None,
        }


class DynamicNeuronPruner(nn.Module):
    """
    动态神经元剪枝器

    基于激活重要性动态剪枝神经元。
    """

    def __init__(self, layer: nn.Module, pruning_threshold: float = 0.1):
        super().__init__()
        self.layer = layer
        self.pruning_threshold = pruning_threshold
        self.pruning_mask: Optional[torch.Tensor] = None
        self.monitor = NeuronActivationMonitor(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 层输出
        """
        output = self.monitor(x)

        if self.pruning_mask is not None:
            output = output * self.pruning_mask.to(output.device)

        return output

    def prune(self) -> int:
        """
        执行剪枝

        Returns:
            被剪枝的神经元数量
        """
        importance = self.monitor.compute_importance()
        if importance is None:
            return 0

        threshold = np.percentile(importance, self.pruning_threshold * 100)
        mask = importance > threshold
        self.pruning_mask = torch.tensor(mask, dtype=torch.float32)

        pruned_count = len(importance) - mask.sum()
        return int(pruned_count)

    def reset(self) -> None:
        """重置剪枝状态"""
        self.pruning_mask = None
        self.monitor.reset()


class NeuronGrowthController(nn.Module):
    """
    神经元生长控制器

    动态生长新神经元以增强网络容量。
    """

    def __init__(
        self,
        input_dim: int,
        initial_hidden_dim: int,
        max_hidden_dim: int = 1024,
        growth_threshold: float = 0.8,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = initial_hidden_dim
        self.max_hidden_dim = max_hidden_dim
        self.growth_threshold = growth_threshold

        # 动态权重
        self.weights = nn.Parameter(torch.randn(initial_hidden_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(initial_hidden_dim))

        # 新增神经元的缓冲
        self._new_neuron_weights: List[torch.Tensor] = []
        self._new_neuron_biases: List[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 层输出
        """
        return F.linear(x, self.weights, self.bias)

    def grow_neurons(self, num_new_neurons: int) -> int:
        """
        生长新神经元

        Args:
            num_new_neurons: 新增神经元数量

        Returns:
            实际新增的神经元数量
        """
        if self.hidden_dim + num_new_neurons > self.max_hidden_dim:
            num_new_neurons = self.max_hidden_dim - self.hidden_dim

        if num_new_neurons <= 0:
            return 0

        # 生成新神经元的权重
        new_weights = nn.Parameter(
            torch.randn(num_new_neurons, self.input_dim) * 0.01
        )
        new_bias = nn.Parameter(torch.zeros(num_new_neurons))

        # 存储到缓冲（稍后合并到主权重）
        self._new_neuron_weights.append(new_weights.detach())
        self._new_neuron_biases.append(new_bias.detach())

        # 临时扩展用于本次前向传播
        with torch.no_grad():
            self.weights[self.hidden_dim : self.hidden_dim + num_new_neurons] = (
                new_weights
            )
            self.bias[self.hidden_dim : self.hidden_dim + num_new_neurons] = new_bias

        self.hidden_dim += num_new_neurons
        return num_new_neurons

    def merge_new_neurons(self) -> None:
        """将新神经元合并到主权重"""
        if not self._new_neuron_weights:
            return

        # 扩展权重矩阵
        total_hidden = self.hidden_dim
        new_weights = nn.Parameter(
            torch.randn(total_hidden, self.input_dim) * 0.01
        )
        new_bias = nn.Parameter(torch.zeros(total_hidden))

        # 复制原有权重
        with torch.no_grad():
            new_weights[: total_hidden - len(self._new_neuron_weights)] = (
                self.weights[: total_hidden - len(self._new_neuron_weights)]
            )
            new_bias[: total_hidden - len(self._new_neuron_biases)] = self.bias[
                : total_hidden - len(self._new_neuron_biases)
            ]

            # 复制新神经元权重
            offset = total_hidden - len(self._new_neuron_weights)
            for i, (w, b) in enumerate(
                zip(self._new_neuron_weights, self._new_neuron_biases)
            ):
                new_weights[offset + i] = w
                new_bias[offset + i] = b

        self.weights = new_weights
        self.bias = new_bias
        self._new_neuron_weights = []
        self._new_neuron_biases = []

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "current_dim": self.hidden_dim,
            "max_dim": self.max_hidden_dim,
            "growth_capacity": self.max_hidden_dim - self.hidden_dim,
            "pending_neurons": len(self._new_neuron_weights),
        }


class BaseNeuron(nn.Module):
    """
    神经元基类

    整合激活监控、动态剪枝和生长控制的通用神经元接口。

    子类需要实现：
    - _compute_activation: 计算神经元激活
    - _update_parameters: 更新神经元参数
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        max_hidden_dim: int = 1024,
        pruning_threshold: float = 0.1,
        growth_threshold: float = 0.8,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_hidden_dim = max_hidden_dim
        self.pruning_threshold = pruning_threshold
        self.growth_threshold = growth_threshold

        # 创建核心层
        self.layer = nn.Linear(input_dim, hidden_dim)

        # 监控和调控组件
        self.monitor = NeuronActivationMonitor(self.layer)
        self.pruner = DynamicNeuronPruner(self.layer, pruning_threshold)
        self.growth_controller = NeuronGrowthController(
            input_dim, hidden_dim, max_hidden_dim, growth_threshold
        )

        # 状态标志
        self._is_pruned = False
        self._last_prune_step = 0
        self._last_growth_step = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            output: 神经元输出
        """
        return self.pruner(x)

    def step(self) -> Dict[str, Any]:
        """
        神经元动态调控步骤

        定期执行剪枝和生长操作。

        Returns:
            调控结果统计
        """
        stats = {"action": "none"}

        # 定期检查是否需要剪枝
        if not self._is_pruned and self.monitor.get_stats()["history_length"] > 100:
            pruned = self.pruner.prune()
            if pruned > 0:
                self._is_pruned = True
                self._last_prune_step = self.monitor.get_stats()["history_length"]
                stats = {"action": "prune", "pruned_count": pruned}

        # 定期检查是否需要生长
        current_dim = self.growth_controller.get_stats()["current_dim"]
        capacity = self.growth_controller.get_stats()["growth_capacity"]

        if capacity > 0 and self.monitor.get_stats()["history_length"] > 0:
            importance = self.monitor.compute_importance()
            if importance is not None and importance.mean() > self.growth_threshold:
                grown = self.growth_controller.grow_neurons(num_new_neurons=4)
                if grown > 0:
                    stats = {"action": "grow", "grown_count": grown}

        return stats

    def reset(self) -> None:
        """重置所有动态状态"""
        self.monitor.reset()
        self.pruner.reset()
        self._is_pruned = False

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "monitor": self.monitor.get_stats(),
            "growth": self.growth_controller.get_stats(),
            "is_pruned": self._is_pruned,
            "last_prune_step": self._last_prune_step,
        }
