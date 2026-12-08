#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
脉冲信号处理模块

编码/解码功能已合并到 PulseEncoder（统一脉冲编码器）。
本模块保留 STDP、STP 可塑性规则和 SpikeProcessing 门面类。

v1.5 合并: SpikeEncoder/SpikeDecoder 的功能已由 PulseEncoder 统一实现，
          此处保留为向后兼容的重导出别名。
"""

import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Dict, Any, Optional, List

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("STDP")

# 编码器/解码器统一使用 PulseEncoder
from .pulse_encoder import PulseEncoder

# 向后兼容：SpikeEncoder 和 SpikeDecoder 现在是 PulseEncoder 的别名
SpikeEncoder = PulseEncoder
SpikeDecoder = PulseEncoder


# DEPRECATED: STDP 类未继承 BasePlasticityRule 基类，与 neural/learning/stdp.py 形成 STDP 概念变体膨胀。
# 优化决策：SNN 接线图优化（STDP 多份重复）
# 新代码请使用 `from common.L3_0_base import BasePlasticityRule` 并继承实现 update() 方法。
# 计划删除时间：v5.0.0 之后评估移除（与 stdp.py 一起迁移到 snn/variants/stdp/ 沉积结构）
class STDP(nn.Module, BaseModule):
    """Spike-Timing-Dependent Plasticity"""

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'activation',
                'type': 'ReLU',
                'args': {}
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, learning_rate: float = 0.01, tau_plus: float = 20.0, tau_minus: float = 20.0,
                 A_plus: float = 0.1, A_minus: float = 0.1,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        """
        初始化STDP

        Args:
            learning_rate: 学习率
            tau_plus: 突触增强时间常数
            tau_minus: 突触抑制时间常数
            A_plus: 突触增强幅度
            A_minus: 突触抑制幅度
        """
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='STDP')

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = 64
        hidden_dim = 128
        output_dim = 64
        context = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.learning_rate = learning_rate
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.A_plus = A_plus
        self.A_minus = A_minus

    def update(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        更新突触权重

        Args:
            pre_spikes: 前突触脉冲 [batch_size, time_steps, pre_dim]
            post_spikes: 后突触脉冲 [batch_size, time_steps, post_dim]
            weights: 突触权重 [pre_dim, post_dim]

        Returns:
            更新后的突触权重 [pre_dim, post_dim]
        """
        batch_size, time_steps, pre_dim = pre_spikes.size()
        _, _, post_dim = post_spikes.size()

        delta_weights = torch.zeros_like(weights)

        for b in range(batch_size):
            for t in range(time_steps):
                pre_mask = (pre_spikes[b, t, :] == 1.0)
                if pre_mask.any():
                    for t_post in range(t + 1, time_steps):
                        post_mask = (post_spikes[b, t_post, :] == 1.0)
                        if post_mask.any():
                            delta_t = t_post - t
                            delta_weights[pre_mask, :] += self.A_plus * \
                                np.exp(-delta_t / self.tau_plus) * post_mask

                post_mask = (post_spikes[b, t, :] == 1.0)
                if post_mask.any():
                    for t_pre in range(t + 1, time_steps):
                        pre_mask = (pre_spikes[b, t_pre, :] == 1.0)
                        if pre_mask.any():
                            delta_t = t_pre - t
                            delta_weights[:, post_mask] -= self.A_minus * \
                                np.exp(-delta_t / self.tau_minus) * pre_mask

        delta_weights *= self.learning_rate

        new_weights = weights + delta_weights
        new_weights = torch.clamp(new_weights, 0, 1)

        return new_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用动态构建的层进行简单的前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            输出张量 [batch_size, output_dim]
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x


class STP(BaseModule):
    """Short-Term Plasticity"""

    def __init__(self, U: float = 0.5, tau_fast: float = 100.0, tau_slow: float = 1000.0):
        """
        初始化STP

        Args:
            U: 利用概率
            tau_fast: 快速恢复时间常数
            tau_slow: 慢速恢复时间常数
        """
        self.U = U
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.x = None
        self.u = None

    def reset(self, pre_dim: int, post_dim: int):
        """
        重置STP状态

        Args:
            pre_dim: 前突触维度
            post_dim: 后突触维度
        """
        self.x = torch.ones(pre_dim, post_dim)
        self.u = torch.zeros(pre_dim, post_dim)

    def update(self, pre_spikes: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        更新突触状态并计算有效权重

        Args:
            pre_spikes: 前突触脉冲 [batch_size, time_steps, pre_dim]
            weights: 突触权重 [pre_dim, post_dim]

        Returns:
            有效权重 [batch_size, time_steps, pre_dim, post_dim]
        """
        batch_size, time_steps, pre_dim = pre_spikes.size()
        post_dim = weights.size(1)

        if self.x is None or self.u is None:
            self.reset(pre_dim, post_dim)

        effective_weights = torch.zeros(
            batch_size, time_steps, pre_dim, post_dim)

        for b in range(batch_size):
            for t in range(time_steps):
                pre_mask = (pre_spikes[b, t, :] == 1.0)

                if pre_mask.any():
                    released = self.u[pre_mask, :] * self.x[pre_mask, :]
                    self.x[pre_mask, :] -= released
                    self.u[pre_mask, :] = self.U + \
                        (self.u[pre_mask, :] - self.U) * \
                        np.exp(-1 / self.tau_fast)
                else:
                    self.x += (1 - self.x) / self.tau_slow
                    self.u += (self.U - self.u) / self.tau_fast

                effective_weights[b, t, :, :] = weights * self.u * self.x

        return effective_weights


class SpikeProcessing(BaseModule):
    """脉冲信号处理门面类

    统一使用 PulseEncoder 进行编码/解码，集成 STDP/STP 可塑性规则。
    """

    def __init__(self, time_steps: int = 10):
        """初始化脉冲信号处理"""
        self.encoder = PulseEncoder(time_steps=time_steps)
        self.decoder = self.encoder  # 同一个实例，编码解码合一
        self.stdp = STDP()
        self.stp = STP()

    def encode(self, data: torch.Tensor, coding_type: str = 'rate', time_steps: int = 10) -> torch.Tensor:
        """编码数据为脉冲序列"""
        return self.encoder.encode(data, encoding_type=coding_type)

    def decode(self, spikes: torch.Tensor, decoding_type: str = 'rate', weights: torch.Tensor = None) -> torch.Tensor:
        """解码脉冲序列为数据"""
        result = self.decoder.decode_spikes(spikes, decoding_type=decoding_type)
        if decoding_type == 'population' and weights is not None:
            result = torch.matmul(result, weights)
        return result

    def update_weights(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """使用STDP更新突触权重"""
        return self.stdp.update(pre_spikes, post_spikes, weights)

    def compute_effective_weights(self, pre_spikes: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """使用STP计算有效突触权重"""
        return self.stp.update(pre_spikes, weights)

    def process_spike_sequence(self, spikes: torch.Tensor, time_steps: int = 10) -> Dict[str, Any]:
        """处理脉冲序列"""
        if spikes.dim() > 3:
            spikes = spikes.flatten(start_dim=2)

        rates = self.decoder.decode_spikes(spikes, decoding_type='rate')
        temporal = self.decoder.decode_spikes(spikes, decoding_type='temporal')

        spike_count = torch.sum(spikes, dim=(1, 2))
        mean_firing_rate = torch.mean(rates, dim=1) if rates.dim() > 1 else rates
        std_firing_rate = torch.std(rates, dim=1) if rates.dim() > 1 else torch.zeros_like(rates)

        return {
            'rates': rates,
            'temporal': temporal,
            'spike_count': spike_count,
            'mean_firing_rate': mean_firing_rate,
            'std_firing_rate': std_firing_rate
        }


def create_spike_processor() -> SpikeProcessing:
    """创建脉冲信号处理器实例"""
    return SpikeProcessing()
