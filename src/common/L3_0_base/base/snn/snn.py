# -*- coding: utf-8 -*-
"""
脉冲神经网络（SNN）基类

提炼自 ConvolutionalSpikingNeuralNetwork 和 RecurrentSpikingNeuralNetwork
的共同 LIF（Leaky Integrate-and-Fire）神经元模型逻辑。

所有 SNN 变体应继承自此基类，通过 lif_step() 方法复用标准 LIF 更新逻辑，
避免重复实现膜电位衰减、脉冲发射、发射后重置等代码。
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class BaseSpikingNeuralNetwork(nn.Module):
    """脉冲神经网络基类 — 统一 LIF 神经元模型工具

    提供标准 LIF（Leaky Integrate-and-Fire）神经元的核心计算方法：
    - lif_step(): 单层 LIF 一步更新（衰减 + 积分 + 阈值比较 + 重置）
    - reset_state(): 重置所有膜电位状态（子类可覆盖）

    子类使用方式：
        def forward(self, x):
            current = self.fc(x)
            spikes, self.hidden_potential = self.lif_step(
                current, self.hidden_potential)
            return spikes
    """

    def __init__(self, threshold: float = 1.0, decay: float = 0.9):
        super().__init__()
        self.threshold = threshold
        self.decay = decay

    def lif_step(
        self,
        input_current: torch.Tensor,
        membrane_potential: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """执行一步 LIF 神经元更新

        Args:
            input_current: 输入电流张量
            membrane_potential: 当前膜电位，None 表示初始化为零

        Returns:
            (spikes, updated_potential): 脉冲张量和更新后的膜电位
        """
        if membrane_potential is None:
            membrane_potential = torch.zeros_like(input_current)

        membrane_potential = self.decay * membrane_potential + input_current
        spikes = (membrane_potential >= self.threshold).float()
        membrane_potential = membrane_potential * (1.0 - spikes)

        return spikes, membrane_potential

    def reset_state(self) -> None:
        """重置膜电位状态，子类应覆盖以重置各自的电位变量"""
        pass


__all__ = ['BaseSpikingNeuralNetwork']
