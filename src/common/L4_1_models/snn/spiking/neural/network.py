#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
脉冲神经网络模型
"""

import torch
import torch.nn as nn
import logging


class SpikingNeuralNetwork(nn.Module):
    """
    脉冲神经网络类
    """

    def __init__(self, input_dim, hidden_dim, output_dim, threshold=1.0, decay=0.9):
        """
        初始化脉冲神经网络

        Args:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            output_dim: 输出维度
            threshold: 脉冲发放阈值
            decay: 膜电位衰减系数
        """
        super(SpikingNeuralNetwork, self).__init__()

        self.logger = logging.getLogger('SpikingNeuralNetwork')
        self.logger.setLevel(logging.INFO)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.threshold = threshold
        self.decay = decay

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

        self.reset_state()

    def reset_state(self):
        """重置网络状态"""
        self.hidden_potential = None
        self.output_potential = None

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            output_spikes: 输出脉冲 [batch_size, output_dim]
        """
        batch_size = x.size(0)

        if self.hidden_potential is None:
            self.hidden_potential = torch.zeros(batch_size, self.hidden_dim)
            self.output_potential = torch.zeros(batch_size, self.output_dim)

        hidden_input = self.fc1(x)

        self.hidden_potential = self.decay * self.hidden_potential + hidden_input

        hidden_spikes = (self.hidden_potential >= self.threshold).float()

        self.hidden_potential = self.hidden_potential * (1 - hidden_spikes)

        output_input = self.fc2(hidden_spikes)

        self.output_potential = self.decay * self.output_potential + output_input

        output_spikes = (self.output_potential >= self.threshold).float()

        self.output_potential = self.output_potential * (1 - output_spikes)

        return output_spikes

    def simulate(self, input_sequence, time_steps=10):
        """
        模拟脉冲序列

        Args:
            input_sequence: 输入序列 [batch_size, seq_len, input_dim]
            time_steps: 时间步数

        Returns:
            spike_sequence: 脉冲序列 [batch_size, time_steps, output_dim]
        """
        batch_size, seq_len, _ = input_sequence.size()
        spike_sequence = []

        self.reset_state()

        for t in range(time_steps):
            current_input = input_sequence[:, t % seq_len, :]

            spikes = self.forward(current_input)
            spike_sequence.append(spikes)

        spike_sequence = torch.stack(spike_sequence, dim=1)

        return spike_sequence

    def rate_coding(self, spikes, time_steps=10):
        """
        速率编码

        Args:
            spikes: 脉冲序列 [batch_size, time_steps, output_dim]
            time_steps: 时间步数

        Returns:
            rates: 脉冲频率 [batch_size, output_dim]
        """
        rates = torch.mean(spikes, dim=1) * time_steps
        return rates
