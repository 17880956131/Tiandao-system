# -*- coding: utf-8 -*-
"""
实时权重集成模块
实现权重的实时集成和动态更新
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple


class RealTimeWeightIntegrator(nn.Module):
    """实时权重集成器"""

    def __init__(self,
                 num_models: int,
                 param_dims: List[Tuple[int, ...]],
                 integration_rate: float = 0.1):
        super().__init__()

        self.num_models = num_models
        self.param_dims = param_dims
        self.integration_rate = integration_rate

        # 集成权重
        self.weights = nn.Parameter(torch.ones(num_models) / num_models)

        # 参数缓冲区
        self.param_buffers = []
        for dims in param_dims:
            self.param_buffers.append(
                nn.Parameter(torch.zeros(num_models, *dims)))

        # 集成后的参数
        self.integrated_params = []
        for dims in param_dims:
            self.integrated_params.append(nn.Parameter(torch.zeros(dims)))

    def integrate_step(self,
                       new_params: List[torch.Tensor],
                       model_idx: Optional[int] = None):
        """
        执行一步集成

        Args:
            new_params: 新参数列表
            model_idx: 模型索引,如果为None则更新所有模型
        """
        if model_idx is None:
            # 更新所有模型
            for i, (param_buffer, new_param) in enumerate(zip(self.param_buffers, new_params)):
                param_buffer.data = (
                    1 - self.integration_rate
                ) * param_buffer.data + self.integration_rate * new_param.unsqueeze(0)
        else:
            # 更新特定模型
            for i, (param_buffer, new_param) in enumerate(zip(self.param_buffers, new_params)):
                param_buffer.data[model_idx] = (
                    1 - self.integration_rate
                ) * param_buffer.data[model_idx] + self.integration_rate * new_param

        # 更新集成参数
        self.update_integrated_params()

    def update_integrated_params(self):
        """更新集成参数"""
        normalized_weights = F.softmax(self.weights, dim=0)

        for i, (param_buffer, integrated_param) in enumerate(zip(self.param_buffers, self.integrated_params)):
            integrated_param.data = torch.sum(
                param_buffer *
                normalized_weights.view(-1, *[1]*len(self.param_dims[i])),
                dim=0
            )

    def get_integrated_params(self) -> List[torch.Tensor]:
        """获取集成后的参数"""
        return self.integrated_params

    def forward(self, dummy_input: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """
        前向传播(仅返回集成参数)

        Args:
            dummy_input: 占位输入

        Returns:
            integrated_params: 集成参数列表
        """
        return self.get_integrated_params()


class DynamicWeightScheduler(nn.Module):
    """动态权重调度器"""

    def __init__(self,
                 num_models: int,
                 temperature: float = 1.0):
        super().__init__()

        self.num_models = num_models
        self.temperature = temperature

        # 性能历史
        self.performance_history = []

        # 学习的权重
        self.learned_weights = nn.Parameter(
            torch.ones(num_models) / num_models)

    def record_performance(self, performance: torch.Tensor):
        """
        记录性能

        Args:
            performance: 性能张量
        """
        self.performance_history.append(performance.detach())

        # 更新权重
        if len(self.performance_history) > 0:
            recent_perf = torch.stack(self.performance_history[-10:])
            mean_perf = recent_perf.mean(dim=0)
            self.learned_weights.data = F.softmax(
                mean_perf / self.temperature, dim=0)

    def get_weights(self) -> torch.Tensor:
        """获取当前权重"""
        return F.softmax(self.learned_weights, dim=0)


class OnlineEnsemble(nn.Module):
    """在线集成"""

    def __init__(self,
                 models: List[nn.Module],
                 use_dynamic_weights: bool = True):
        super().__init__()

        self.models = nn.ModuleList(models)
        self.use_dynamic_weights = use_dynamic_weights

        if use_dynamic_weights:
            self.weight_scheduler = DynamicWeightScheduler(len(models))
        else:
            self.register_buffer(
                'fixed_weights', torch.ones(len(models)) / len(models))

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            results: 结果字典
        """
        # 所有模型前向传播
        model_outputs = []
        for model in self.models:
            model_outputs.append(model(x))

        # 获取权重
        if self.use_dynamic_weights:
            weights = self.weight_scheduler.get_weights()
        else:
            weights = self.fixed_weights

        # 加权集成
        if len(model_outputs) > 0:
            outputs_stack = torch.stack(model_outputs, dim=1)
            weights_expanded = weights.view(
                1, -1, *[1]*(len(outputs_stack.shape)-2))
            ensemble_output = (outputs_stack * weights_expanded).sum(dim=1)
        else:
            ensemble_output = None

        return {
            'ensemble_output': ensemble_output,
            'model_outputs': model_outputs,
            'weights': weights
        }

    def update_weights(self, performance: torch.Tensor):
        """
        更新权重

        Args:
            performance: 性能张量
        """
        if self.use_dynamic_weights:
            self.weight_scheduler.record_performance(performance)


def create_real_time_integrator(num_models: int,
                                param_dims: List[Tuple[int, ...]]) -> RealTimeWeightIntegrator:
    """创建实时权重集成器"""
    return RealTimeWeightIntegrator(num_models, param_dims)


if __name__ == "__main__":
    # 创建测试模型
    num_models = 3
    param_dims = [(64, 10), (64,), (32, 64), (32,)]

    # 创建集成器
    integrator = create_real_time_integrator(num_models, param_dims)

    # 模拟更新参数
    for step in range(10):
        new_params = [
            torch.randn(dims) * 0.1
            for dims in param_dims
        ]
        integrator.integrate_step(new_params)

    # 获取集成参数
    integrated = integrator.get_integrated_params()

    print(f"集成参数数量: {len(integrated)}")
    print("实时权重集成器创建成功!")
