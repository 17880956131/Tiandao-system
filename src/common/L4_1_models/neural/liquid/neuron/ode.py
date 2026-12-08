# -*- coding: utf-8 -*-
"""
液态时间常数神经元 — LTC 输入依赖时间常数 + 隐式动力学
=========================================================

对标 EMMA 框架的 LTC (Liquid Time-Constant Network) 核心算法:

  EMMA 论文关键:
    "LTC的时间常数不是固定的，而是随着输入信号动态调整。
     每个神经元的动态方程包含两部分:
      - 一部分与输入信号相关，建模外部驱动力
      - 另一部分包含更多隐式变量，天然建模隐式动力学(如摩擦力)"

  数学形式:
    dh/dt = - (1/τ(x)) ⊙ h + S(x) ⊙ tanh(W·h + b)
    其中:
      τ(x) = τ_min + (τ_max - τ_min) · σ(W_τ·x + b_τ)
      S(x)  = σ(W_s·x + b_s)

  关键创新:
    1. 时间常数 τ 随输入 x 动态变化 (不是固定值)
    2. 隐式状态维度 > 可观察状态维度 (建模不可观测物理量)
    3. 用 ODE 求解器在连续时间上积分 (不依赖离散时间步)

Tiandao 对接:
  - 替代 FixedLiquidNeuron 中的固定 τ
  - 世界模型用 LTC 替代简单 MLP 转移矩阵
  - LiquidCognitiveBridge 用 LTC 替代 LIF 膜电位动力学
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class LTCCell(BaseModule):
    """LTC 单个神经元细胞的连续时间动力学

    dh/dt = - (1/τ(x)) · h + S(x) · tanh(W·h + W_x·x + b)

    τ(x) 随输入动态: τ = τ_base + Δτ · σ(W_τ·x)
    S(x) 突触强度:     S = σ(W_s·x + b_s)
    """

    def __init__(self, input_dim: int, state_dim: int,
                 tau_min: float = 0.1, tau_max: float = 5.0,
                 implicit_scale: float = 2.0):
        self.input_dim = input_dim
        self.state_dim = state_dim
        self.implicit_dim = int(state_dim * implicit_scale)

        self.tau_min = tau_min
        self.tau_max = tau_max

        # 隐式动力学权重 (不可观测的物理量建模)
        self._W_h = np.random.randn(self.implicit_dim, state_dim).astype(np.float32) * 0.1
        self._W_x = np.random.randn(self.implicit_dim, input_dim).astype(np.float32) * 0.1
        self._b = np.zeros(self.implicit_dim, dtype=np.float32)

        # 时间常数网络: τ(x) = τ_min + (τ_max-τ_min) · σ(W_τ·x)
        self._W_tau = np.random.randn(state_dim, input_dim).astype(np.float32) * 0.05
        self._b_tau = np.zeros(state_dim, dtype=np.float32)

        # 突触强度: S = σ(W_s·x + b_s)
        self._W_s = np.random.randn(state_dim, input_dim).astype(np.float32) * 0.1
        self._b_s = np.ones(state_dim, dtype=np.float32) * 0.5

        # 遗忘门 γ = σ(W_γ·x)
        self._W_gamma = np.random.randn(state_dim, self.implicit_dim).astype(np.float32) * 0.1

    def compute_derivative(self, h: np.ndarray,
                            x: np.ndarray) -> np.ndarray:
        """计算 dh/dt

        Args:
            h: 当前隐状态 (state_dim,)
            x: 外部输入 (input_dim,)

        Returns:
            dh_dt: 状态导数 (state_dim,)
        """
        h = h.astype(np.float64)
        x = x.astype(np.float64)

        # 1. 时间常数
        tau_raw = self._W_tau @ x + self._b_tau
        tau = self.tau_min + (self.tau_max - self.tau_min) / (1.0 + np.exp(-tau_raw))

        # 2. 隐式动力学前向
        implicit = np.tanh(self._W_h @ h + self._W_x @ x + self._b)

        # 3. 遗忘门
        gamma = 1.0 / (1.0 + np.exp(-self._W_gamma @ implicit))

        # 4. 突触强度
        S_raw = self._W_s @ x + self._b_s
        S = 1.0 / (1.0 + np.exp(-S_raw))

        # 5. dh/dt
        leakage = -(1.0 / tau) * h
        excitation = S * np.tanh(implicit[:self.state_dim])
        dh_dt = (1.0 - gamma) * leakage + gamma * excitation

        return dh_dt.astype(np.float32)

    def compute_tau(self, x: np.ndarray) -> np.ndarray:
        """返回当前输入下的动态时间常数"""
        x = x.astype(np.float64)
        tau_raw = self._W_tau @ x + self._b_tau
        return (self.tau_min + (self.tau_max - self.tau_min) /
                (1.0 + np.exp(-tau_raw))).astype(np.float32)


class LiquidNeuronODE(BaseModule):
    """液态时间常数神经网络 — 对标 EMMA LTC

    连续时间 ODE:
      dh/dt = f(h, x, θ, τ(x))

    特性:
      1. τ(x) 随输入动态变化 → 建模外部驱动力
      2. 隐式变量数 > 可观察变量数 → 建模摩擦力等不可观测物理量
      3. RK4 积分 → 连续时间求解，不依赖离散步长

    用法:
      ltc = LiquidNeuronODE(input_dim=100, state_dim=64)
      h = np.zeros(64)
      for t in range(100):
          x_t = get_input(t)
          h = ltc.step(h, x_t, dt=0.03)
    """

    def __init__(self, input_dim: int = 100, state_dim: int = 64,
                 tau_min: float = 0.1, tau_max: float = 5.0,
                 implicit_scale: float = 2.0):
        self.input_dim = input_dim
        self.state_dim = state_dim
        self.implicit_scale = implicit_scale

        self.cell = LTCCell(
            input_dim=input_dim, state_dim=state_dim,
            tau_min=tau_min, tau_max=tau_max,
            implicit_scale=implicit_scale,
        )

        self._h = np.zeros(state_dim, dtype=np.float32)
        self._step_count = 0
        self._tau_history: List[float] = []

    def step(self, x: np.ndarray, dt: float = 0.03) -> np.ndarray:
        """单步 RK4 积分

        Args:
            x: 输入向量 (input_dim,)
            dt: 时间步长 (秒), 对标 EMMA min(0.03, 1/fps)

        Returns:
            h_new: 更新后的隐状态
        """
        h = self._h.astype(np.float64)
        x = x.astype(np.float64)

        # RK4
        k1 = self.cell.compute_derivative(h, x)
        k2 = self.cell.compute_derivative(h + 0.5 * dt * k1, x)
        k3 = self.cell.compute_derivative(h + 0.5 * dt * k2, x)
        k4 = self.cell.compute_derivative(h + dt * k3, x)

        h_new = h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self._h = h_new.astype(np.float32)

        self._tau_history.append(
            float(np.mean(self.cell.compute_tau(x.astype(np.float32))))
        )
        if len(self._tau_history) > 1000:
            self._tau_history = self._tau_history[-500:]

        self._step_count += 1
        return self._h.copy()

    def forward_sequence(self, X: np.ndarray,
                          dt: float = 0.03) -> np.ndarray:
        """处理完整时间序列

        Args:
            X: (T, input_dim) 输入序列
            dt: 时间步长

        Returns:
            H: (T, state_dim) 隐状态序列
        """
        T = X.shape[0]
        H = np.zeros((T, self.state_dim), dtype=np.float32)
        self.reset()

        for t in range(T):
            H[t] = self.step(X[t], dt=dt)

        return H

    def forward_with_implicit(self, X: np.ndarray,
                                dt: float = 0.03) -> Dict[str, np.ndarray]:
        """前向传播并输出隐式动力学信息

        对标 EMMA 的"隐式动力学建模"：
          返回 (显式状态, 隐式近似, 时间常数序列)

        Args:
            X: (T, input_dim)

        Returns:
            {explicit_states, implicit_states, tau_sequence, dh_dt_sequence}
        """
        T = X.shape[0]
        H_exp = np.zeros((T, self.state_dim), dtype=np.float32)
        H_imp = np.zeros((T, self.cell.implicit_dim), dtype=np.float32)
        Taus = np.zeros(T, dtype=np.float32)
        DH = np.zeros((T, self.state_dim), dtype=np.float32)

        self.reset()
        h = np.zeros(self.state_dim, dtype=np.float32)

        for t in range(T):
            H_exp[t] = self.step(X[t], dt=dt)
            h_imp = np.tanh(
                self.cell._W_h @ H_exp[t].astype(np.float64) +
                self.cell._W_x @ X[t].astype(np.float64) +
                self.cell._b
            )
            H_imp[t] = h_imp.astype(np.float32)
            Taus[t] = np.mean(self.cell.compute_tau(X[t].astype(np.float32)))
            DH[t] = self.cell.compute_derivative(
                H_exp[t].astype(np.float64), X[t].astype(np.float64)
            )

        return {
            "explicit_states": H_exp,
            "implicit_states": H_imp,
            "tau_sequence": Taus,
            "dh_dt_sequence": DH,
        }

    def predict_physical_params(self, H: np.ndarray,
                                  param_dim: int = 10) -> np.ndarray:
        """从隐状态序列预测物理参数

        对标 EMMA LTC→全连接→参数 的输出管道。
        """
        final_h = H[-1]
        params = np.tanh(final_h[:param_dim])
        return params

    def reset(self):
        self._h = np.zeros(self.state_dim, dtype=np.float32)
        self._step_count = 0
        self._tau_history.clear()

    @property
    def state(self) -> np.ndarray:
        return self._h.copy()

    @property
    def avg_tau(self) -> float:
        if not self._tau_history:
            return 0.0
        return float(np.mean(self._tau_history[-50:]))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "state_dim": self.state_dim,
            "implicit_dim": self.cell.implicit_dim,
            "step_count": self._step_count,
            "avg_tau": round(self.avg_tau, 4),
            "tau_min": self.cell.tau_min,
            "tau_max": self.cell.tau_max,
        }


__all__ = ["LiquidNeuronODE", "LTCCell"]
