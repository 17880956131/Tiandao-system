# -*- coding: utf-8 -*-
"""液态时间常数神经元 — Liquid Time-Constant Neuron

LTC 神经元特点:
  - 时间常数 τ 不是固定的, 而是动态变化的
  - τ 越大 → 响应越慢, 整合时间越长
  - τ 越小 → 响应越快, 脉冲越快
  - τ 由输入信号强度和历史状态决定

用于液态桥接层:
  - 不同上游网络使用不同 τ_base
  - 视觉: τ=8.0 → 快速响应
  - 语言: τ=15.0 → 中等整合
  - 推理: τ=25.0 → 慢速深度整合
  - 运动: τ=5.0 → 快速输出
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class LTCState:
    """LTC神经元状态"""
    h: np.ndarray           # 膜电位
    spike: np.ndarray       # 脉冲输出
    tau: np.ndarray         # 当前时间常数
    refractory: np.ndarray  # 不应期


@dataclass
class LiquidTimeConstantNeuronL135:
    """液态时间常数神经元

    Args:
        n_input: 输入维度
        n_hidden: 隐藏层神经元数
        tau_base: 基础时间常数
        dt: 时间步长
        tau_min: 最小时间常数
        tau_max: 最大时间常数
    """
    n_input: int
    n_hidden: int
    tau_base: float = 15.0
    dt: float = 0.1
    tau_min: float = 1.0
    tau_max: float = 50.0

    _W: np.ndarray = field(default=None, init=False)
    _h: np.ndarray = field(default=None, init=False)
    _tau: np.ndarray = field(default=None, init=False)

    def __post_init__(self):
        self._W = np.random.randn(self.n_hidden, self.n_input).astype(np.float32) * 0.1
        self._h = np.zeros(self.n_hidden, dtype=np.float32)
        self._tau = np.full(self.n_hidden, self.tau_base, dtype=np.float32)

    def step(self, input_signal: np.ndarray) -> LTCState:
        """单次LTC神经元更新

        Args:
            input_signal: 输入信号向量

        Returns:
            LTCState: 神经元状态
        """
        if len(input_signal) < self.n_input:
            padded = np.zeros(self.n_input, dtype=np.float32)
            padded[:len(input_signal)] = input_signal
            input_signal = padded
        elif len(input_signal) > self.n_input:
            input_signal = input_signal[:self.n_input]

        # 动态时间常数更新: 输入越强 → τ 越小 → 响应越快
        input_norm = np.linalg.norm(input_signal)
        tau_factor = 1.0 - min(0.5, input_norm * 0.1)
        self._tau = np.clip(
            self.tau_base * tau_factor + self._tau * 0.9,
            self.tau_min, self.tau_max
        )

        # LTC 膜电位更新
        I = self._W @ input_signal.astype(np.float32)
        self._h += self.dt * (-self._h / self._tau + I)

        # 脉冲生成 (阈值 = 1.0)
        spike = (self._h > 1.0).astype(np.float32)

        # 重置脉冲神经元
        self._h -= spike * 0.8

        return LTCState(
            h=self._h.copy(),
            spike=spike,
            tau=self._tau.copy(),
            refractory=spike * 0.5,
        )

    def reset(self):
        """重置神经元状态"""
        self._h = np.zeros(self.n_hidden, dtype=np.float32)
        self._tau = np.full(self.n_hidden, self.tau_base, dtype=np.float32)


@dataclass
class LiquidNeuronPopulationNeuron:
    """液态神经元群体"""
    n_neurons: int
    n_input: int = 256
    tau_base: float = 15.0

    _neurons: LiquidTimeConstantNeuronL135 = field(default=None, init=False)
    _membrane: np.ndarray = field(default=None, init=False)

    def __post_init__(self):
        self._neurons = LiquidTimeConstantNeuronL135(
            n_input=self.n_input,
            n_hidden=self.n_neurons,
            tau_base=self.tau_base,
        )
        self._membrane = np.zeros(self.n_neurons, dtype=np.float32)

    def step(self, spikes: np.ndarray) -> Dict[str, Any]:
        """群体更新"""
        state = self._neurons.step(spikes)
        self._membrane = state.h
        return {
            "membrane": self._membrane,
            "spikes": state.spike,
            "active_count": int(np.sum(state.spike > 0)),
            "tau_mean": float(np.mean(state.tau)),
        }

    def reset(self):
        self._neurons.reset()
        self._membrane = np.zeros(self.n_neurons, dtype=np.float32)


__all__ = ["LTCState", "LiquidTimeConstantNeuronL135", "LiquidNeuronPopulationNeuron"]
