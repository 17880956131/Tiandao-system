# -*- coding: utf-8 -*-
"""液态时间常数 (LTC) 神经元 — 自适应时间常量 + 群体脉冲

液态神经元的定义:
  τ(t) = τ_base + f(W_in·x(t) + W_rec·h(t-1) + b)
  h(t) = (1 - dt/τ(t))·h(t-1) + dt/τ(t)·tanh(W·x + U·(r⊙h(t-1)))

关键特性:
  1. 时间常数 τ 不固定 — 根据输入/状态自适应变化
     → 输入强 → τ 小 → 响应快 (快速通道)
     → 输入弱 → τ 大 → 响应慢 (缓慢整合)

  2. ODE solver — 用 RK2 (中点法) 替代简单欧拉
     → 更接近真实生物神经元的连续动态

  3. 群体异步 — 每个神经元独立 τ, 无需全局时钟

与现有 SNN (LIFNeuronArray) 的关系:
  LIF: 固定 τ=20.0, 固定阈值, 全同步
  LTC: 每个神经元 τ_i 独立变化, 无全局同步

用法:
  ltc = LiquidNeuronPopulation(128, tau_base=10.0)
  h = ltc.step(x, h_prev)          # 单步 ODE 求解
  h_seq = ltc.forward_sequence(x_seq)  # 批量时序处理
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.liquid_neuron_types import NeuronState

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
_logger = logging.getLogger(__name__)

# L8 降级：torch 不可用时 numpy 版仍可运行
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError as e:  # noqa: BLE001
    _logger.debug("neuron 执行失败: %s", e)
    torch = None
    nn = object
    _TORCH_AVAILABLE = False

logger = logging.getLogger("LTC")


# [P371 2026-09-30] 下方 numpy 版（LiquidTimeConstantNeuronNeuronL4 / LiquidNeuronPopulationNeuronL4）
# 状态：deprecated（研究参考）→ 可训练推理请用 torch 版 LiquidNeuronPopulationTorch（本文件 220 行起，P213-SIOF 可增长）
class LiquidTimeConstantNeuronNeuronL4(BaseModule):
    """LTC 神经元 — 自适应时间常数

    公式 (简化版):
      τ = softplus(W_tau·[x, h] + b_tau)  + τ_min
      dz/dt = -z/τ + S(W·x + U·h + b)
      ═══  离散化 (RK2)  ═══
      z_mid = z + 0.5·dt·(-z/τ + S(W·x + U·h + b))
      z_new = z + dt·(-z_mid/τ + S(W·x + U·z_mid + b))

    突触连接 (STDP 可更新):
      W_in:  输入→神经元  [n_hidden, n_input]
      W_rec: 循环连接      [n_hidden, n_hidden]  (稀疏, 动态拓扑)
      W_tau: τ 控制器      [n_hidden, n_hidden + n_input]
    """

    def __init__(self, n_input: int, n_hidden: int,
                  tau_base: float = 20.0, tau_min: float = 2.0,
                  dt: float = 0.1, spike_threshold: float = 0.8):
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.tau_min = tau_min
        self.dt = dt
        self.threshold = spike_threshold

        scale = np.sqrt(2.0 / (n_input + n_hidden))

        self.W_in = np.random.randn(n_hidden, n_input).astype(np.float32) * scale
        self.W_rec = np.random.randn(n_hidden, n_hidden).astype(np.float32) * scale * 0.3
        self.W_tau = np.random.randn(n_hidden, n_hidden + n_input).astype(np.float32) * 0.5
        self.b_tau = np.ones(n_hidden, dtype=np.float32) * tau_base
        self.b = np.zeros(n_hidden, dtype=np.float32)

        self._h = np.zeros(n_hidden, dtype=np.float32)
        self._r = np.ones(n_hidden, dtype=np.float32)

    def step(self, x: np.ndarray, h_prev: np.ndarray = None
              ) -> NeuronState:
        """单步 RK2 ODE 正向

        Args:
            x: 输入 [n_input]
            h_prev: 上一时刻隐状态 [n_hidden]

        Returns:
            NeuronState (h, tau, r, membrane, spike)
        """
        h = h_prev if h_prev is not None else self._h
        h = h.astype(np.float32)
        x = x.ravel().astype(np.float32)[:self.n_input]
        if len(x) < self.n_input:
            x = np.pad(x, (0, self.n_input - len(x)))

        # 1. 计算动态 τ (softplus确保>0)
        tau_input = np.concatenate([x, h])
        tau_raw = self.W_tau @ tau_input + self.b_tau
        tau = np.log(1.0 + np.exp(tau_raw)) + self.tau_min
        tau = np.clip(tau, self.tau_min, 100.0)

        # 2. 门控向量 r (LSTM-style, 控制循环连接的强度)
        g = 1.0 / (1.0 + np.exp(-(self.W_rec[:h.shape[0], :h.shape[0]] @ h * 0.1)))
        self._r = g

        # 3. 突触整合
        synaptic = self.W_in @ x + (self.W_rec @ (g * h)) + self.b

        # 4. RK2 ODE 求解
        def f(z):
            return -z / np.maximum(tau, 1e-6) + np.tanh(z + synaptic)

        z_mid = h + 0.5 * self.dt * f(h)
        z_new = h + self.dt * f(z_mid)

        # 5. 脉冲发放
        spike = (np.abs(z_new) >= self.threshold).astype(np.float32)

        self._h = z_new

        return NeuronState(
            h=z_new, tau=tau, r=g,
            membrane=z_new,
            spike=spike,
        )

    def forward_sequence(self, x_seq: np.ndarray,
                          return_all: bool = False) -> np.ndarray:
        """批量时序处理

        Args:
            x_seq: [time_steps, n_input]
            return_all: True → 返回全部隐状态

        Returns:
            h_final [n_hidden] 或 h_all [time_steps, n_hidden]
        """
        T = x_seq.shape[0]
        h_all = np.zeros((T, self.n_hidden), dtype=np.float32)
        h = np.zeros(self.n_hidden, dtype=np.float32)

        for t in range(T):
            state = self.step(x_seq[t], h)
            h = state.h
            h_all[t] = h

        return h_all if return_all else h

    def reset(self):
        self._h = np.zeros(self.n_hidden, dtype=np.float32)
        self._r = np.ones(self.n_hidden, dtype=np.float32)


class LiquidNeuronPopulationNeuronL4(BaseModule):
    """LTC 神经元群体 — 多个神经元 + 侧抑制

    大脑式特性:
      - 每个神经元独立 τ (异步)
      - 赢者通吃 (winner-take-all) 侧抑制
      - 群体发放率 → 输出编码
    """

    def __init__(self, n_neurons: int, n_input: int = None,
                  tau_base: float = 20.0, inh_strength: float = -0.2):
        self.n_neurons = n_neurons
        self.n_input = n_input or n_neurons // 2
        self._inh = inh_strength

        self._neurons = [
            LiquidTimeConstantNeuronNeuronL4(self.n_input, 1 if i < n_neurons // 2 else 1,
                                      tau_base + np.random.uniform(-5, 5))
            for i in range(n_neurons)
        ]

    def step(self, x: np.ndarray) -> dict:
        """一步群体计算"""
        spikes = []
        membranes = []
        taus = []

        for i, neuron in enumerate(self._neurons):
            xi = x if i < len(x) else x[:len(x)//2]
            state = neuron.step(xi)
            spikes.append(float(state.spike[0]) if len(state.spike) > 0 else 0.0)
            membranes.append(float(state.membrane[0]) if len(state.membrane) > 0 else 0.0)
            taus.append(float(np.mean(state.tau)))

        # 赢者通吃: 最大放电者抑制其他
        s_arr = np.array(spikes)
        mem_arr = np.array(membranes)
        winner = int(np.argmax(mem_arr))

        # 侧抑制
        for i in range(self.n_neurons):
            if i != winner and s_arr[i] > 0:
                self._neurons[i]._h *= 0.5  # 被抑制的神经元衰减

        return {
            "spikes": s_arr,
            "membrane": mem_arr,
            "taus": np.array(taus),
            "winner": winner,
            "active_count": int(np.sum(s_arr > 0)),
        }


# ═══════════════════════════════════════════════════════════════
# Torch 版 LTC 神经元种群（P212-SIOF：n_neurons 纳入可增长位点）
# 向量化替代列表循环，支持动态 n_neurons 增长扩展
# ═══════════════════════════════════════════════════════════════

if _TORCH_AVAILABLE:

    class LiquidNeuronPopulationTorch(nn.Module):
        """LTC 神经元种群（torch 版）— 向量化 + 动态 n_neurons 增长

        与 numpy 版 LiquidNeuronPopulationNeuronL4 数学等价：
          - 每个神经元独立自适应时间常数 τ
          - 赢者通吃（WTA）侧抑制
          - 群体发放率 → 输出编码

        关键差异：
          1. 向量化：n_neurons 作为 batch 维，替代 Python 列表循环
          2. torch.nn.Parameter：权重可训练、支持梯度
          3. grow_neurons()：n_neurons 增长时正确扩展权重矩阵（SIOF 可增长位点）
          4. register_buffer：隐状态不参与梯度但随模型移动设备

        用法:
          pop = LiquidNeuronPopulationTorch(n_neurons=64, n_input=32)
          out = pop(x)              # 单步 [n_neurons]
          pop.grow_neurons(128)     # 增长到 128 神经元（保留旧权重）
        """

        def __init__(self, n_neurons: int, n_input: int,
                     tau_base: float = 20.0, tau_min: float = 2.0,
                     dt: float = 0.1, spike_threshold: float = 0.8,
                     inh_strength: float = -0.2):
            super().__init__()
            self.n_neurons = n_neurons
            self.n_input = n_input
            self.tau_base = tau_base
            self.tau_min = tau_min
            self.dt = dt
            self.threshold = spike_threshold
            self.inh_strength = inh_strength

            scale = float(np.sqrt(2.0 / (n_input + n_neurons)))

            # 权重矩阵（向量化，n_neurons 作为第一维）
            # W_in:  [n_neurons, n_input]          每个神经元的输入权重
            # W_rec: [n_neurons]                    每个神经元的自连接权重（对角）
            # W_tau: [n_neurons, n_input + 1]      τ 控制器（输入 + 自身隐状态）
            # b_tau: [n_neurons]                    τ 偏置
            # b:     [n_neurons]                    激活偏置
            self.W_in = nn.Parameter(torch.randn(n_neurons, n_input) * scale)
            self.W_rec = nn.Parameter(torch.randn(n_neurons) * scale * 0.3)
            self.W_tau = nn.Parameter(torch.randn(n_neurons, n_input + 1) * 0.5)
            self.b_tau = nn.Parameter(torch.ones(n_neurons) * tau_base)
            self.b = nn.Parameter(torch.zeros(n_neurons))

            # 隐状态（buffer，不参与梯度，随模型移动设备）
            self.register_buffer('_h', torch.zeros(n_neurons))
            self.register_buffer('_r', torch.ones(n_neurons))

            # [P213-R1] 参数版本号：grow_neurons 成功后自增，
            # 供外部（训练引擎/装配方）检测结构变化并重建优化器
            self._param_version = 0

        def forward(self, x: torch.Tensor, h_prev: torch.Tensor = None) -> dict:
            """单步前向（向量化，数学等价于 numpy 版）

            Args:
                x: 输入 [n_input] 或 [batch, n_input]
                h_prev: 上一时刻隐状态 [n_neurons]（None 用内部状态）

            Returns:
                dict: spikes, membrane, taus, winner, active_count, h
            """
            h = h_prev if h_prev is not None else self._h
            if x.dim() == 1:
                x = x.unsqueeze(0)  # [1, n_input]
            x = x[:, :self.n_input]
            if x.shape[1] < self.n_input:
                x = torch.nn.functional.pad(x, (0, self.n_input - x.shape[1]))

            # 1. 动态 τ: softplus(W_tau @ [x, h] + b_tau) + tau_min
            tau_x = (self.W_tau[:, :self.n_input] @ x.t()).squeeze(-1)  # [n_neurons]
            tau_h = self.W_tau[:, self.n_input:] * h.unsqueeze(-1)  # [n_neurons, 1]
            tau_raw = tau_x + tau_h.squeeze(-1) + self.b_tau
            tau = torch.nn.functional.softplus(tau_raw) + self.tau_min
            tau = torch.clamp(tau, self.tau_min, 100.0)

            # 2. 门控 g（LSTM-style，控制循环连接强度）
            g = torch.sigmoid(self.W_rec * h * 0.1)
            self._r = g.detach()

            # 3. 突触整合
            synaptic = (self.W_in @ x.t()).squeeze(-1) + self.W_rec * (g * h) + self.b

            # 4. RK2 ODE 求解（向量化）
            def f(z):
                return -z / torch.clamp(tau, min=1e-6) + torch.tanh(z + synaptic)

            z_mid = h + 0.5 * self.dt * f(h)
            z_new = h + self.dt * f(z_mid)

            # 5. 脉冲发放
            spike = (z_new.abs() >= self.threshold).float()

            # 6. 赢者通吃侧抑制：最大膜电位者抑制其他发放神经元
            winner = int(torch.argmax(z_new.abs()).item())
            mask = (torch.arange(self.n_neurons, device=z_new.device) != winner) & (spike > 0)
            z_new = z_new.clone()
            z_new[mask] *= 0.5  # 被抑制的神经元衰减

            self._h = z_new.detach()

            return {
                "spikes": spike,
                "membrane": z_new,
                "taus": tau,
                "winner": winner,
                "active_count": int((spike > 0).sum().item()),
                "h": z_new,
            }

        def forward_sequence(self, x_seq: torch.Tensor,
                              return_all: bool = False) -> torch.Tensor:
            """批量时序处理

            Args:
                x_seq: [time_steps, n_input]
                return_all: True → 返回全部隐状态 [T, n_neurons]

            Returns:
                h_final [n_neurons] 或 h_all [T, n_neurons]
            """
            T = x_seq.shape[0]
            h_all = torch.zeros(T, self.n_neurons, device=x_seq.device)
            h = torch.zeros(self.n_neurons, device=x_seq.device)
            for t in range(T):
                out = self.forward(x_seq[t], h)
                h = out["h"]
                h_all[t] = h.detach()
            return h_all if return_all else h

        @torch.no_grad()
        def grow_neurons(self, new_n: int) -> dict:
            """增长 n_neurons（SIOF 可增长位点核心方法）

            扩展所有权重矩阵的第0维，保留旧神经元参数，新神经元按原初始化规则生成。
            只增不减（new_n < n_neurons 时记录警告并跳过）。

            Args:
                new_n: 目标神经元数量（必须 >= 当前 n_neurons）

            Returns:
                dict: old_n, new_n, added, status
            """
            old_n = self.n_neurons
            if new_n <= old_n:
                return {"old_n": old_n, "new_n": new_n, "added": 0,
                        "status": "skipped (new_n <= old_n)"}
            if new_n == old_n:
                return {"old_n": old_n, "new_n": new_n, "added": 0,
                        "status": "no_change"}

            added = new_n - old_n
            device = self.W_in.device
            scale = float(np.sqrt(2.0 / (self.n_input + new_n)))

            # 扩展 W_in: [old_n, n_input] → [new_n, n_input]
            new_W_in = torch.cat([
                self.W_in.data,
                torch.randn(added, self.n_input, device=device) * scale
            ], dim=0)

            # 扩展 W_rec: [old_n] → [new_n]
            new_W_rec = torch.cat([
                self.W_rec.data,
                torch.randn(added, device=device) * scale * 0.3
            ], dim=0)

            # 扩展 W_tau: [old_n, n_input+1] → [new_n, n_input+1]
            new_W_tau = torch.cat([
                self.W_tau.data,
                torch.randn(added, self.n_input + 1, device=device) * 0.5
            ], dim=0)

            # 扩展 b_tau: [old_n] → [new_n]
            new_b_tau = torch.cat([
                self.b_tau.data,
                torch.ones(added, device=device) * self.tau_base
            ], dim=0)

            # 扩展 b: [old_n] → [new_n]
            new_b = torch.cat([
                self.b.data,
                torch.zeros(added, device=device)
            ], dim=0)

            # 扩展 buffer: _h, _r
            new_h = torch.cat([self._h, torch.zeros(added, device=device)], dim=0)
            new_r = torch.cat([self._r, torch.ones(added, device=device)], dim=0)

            # 原地更新参数（保持 nn.Parameter 类型）
            self.W_in.data = new_W_in
            self.W_rec.data = new_W_rec
            self.W_tau.data = new_W_tau
            self.b_tau.data = new_b_tau
            self.b.data = new_b
            self._h = new_h
            self._r = new_r
            self.n_neurons = new_n
            self._param_version += 1  # [P213-R1] 结构变化信号

            return {
                "old_n": old_n,
                "new_n": new_n,
                "added": added,
                "status": "grown",
            }

        def get_param_version(self) -> int:
            """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
            return int(getattr(self, '_param_version', 0))

        def reset(self):
            """重置隐状态"""
            self._h.zero_()
            self._r.fill_(1.0)

        def extra_repr(self) -> str:
            return (f"n_neurons={self.n_neurons}, n_input={self.n_input}, "
                    f"tau_base={self.tau_base}, dt={self.dt}")


    __all_torch__ = ["LiquidNeuronPopulationTorch"]
else:
    __all_torch__ = []
