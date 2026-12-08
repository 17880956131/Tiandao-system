# -*- coding: utf-8 -*-
"""
SNN 编解码模块 — 脑液编排器的脉冲编码器 / 脉冲解码器

从 orchestrator.py 按规则 G（文件行数硬约束）拆出（2026-10-28，原 orchestrator.py
1133 行 > 1000 红线）。语义零改动：纯位置迁移 + 独立 import 区。

  SNNEncoder — 速率编码: 输入电流 → LIF 神经元 → 脉冲序列（可反传）
  SNNDecoder — 脉冲解码: 液态状态 → 脉冲 → 发放率 → 认知更新量（可反传）

依赖:
  surrogate_gradient（可选降级: 不可用时退化为纯阶跃, 梯度=0 但不 crash）
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base import BaseModule
from common.L4_1_models.liquid import DEFAULT_ENTITY_DIM

# [2026-08-01 P0-3] 替代梯度 — 优雅降级导入（与 orchestrator.py 同源复制）
try:
    from common.L4_1_models.snn.surrogate_gradient import (
        surrogate_spike_apply as _ssa,
    )

    _SURROGATE_OK = True
except Exception as _sg_err:
    _ssa = None  # type: ignore
    _SURROGATE_OK = False
    import logging

    logging.getLogger("BrainFluidOrchestrator").warning(
        "[P0-3] surrogate_gradient 不可用（%s），SNN 编解码仅支持 no_grad 推理路径。",
        _sg_err,
    )


# ═══════════════════════════════════════════════════════════
# 2. SNNEncoder — 输入电流 → LIF 神经元 → 脉冲序列
# ═══════════════════════════════════════════════════════════


class SNNEncoder(nn.Module, BaseModule):  # type: ignore[misc,valid-type]
    """
    SNN编码器: 输入电流 → LIF神经元 → 脉冲序列

    [P0-3a 2026-08-01 改造]
      - 继承 nn.Module，引入可训练的输入投影（input_proj），把电流特征映射到 LIF 输入空间
      - forward() 走 torch 张量 + 统一 surrogate_spike_apply（sigmoid 导数形式，与方案一致），支持 autograd
      - encode() 保留 numpy 旧接口，内部调用 forward(torch.no_grad) 再转 numpy，100% 向后兼容
      - 去除 with torch.no_grad()，保证脉冲编码过程的梯度流不被切断

    维度显式公式（经验 #1289217）：
      forward:  current (B, F_in)            → spikes (B, num_neurons, time_steps), membrane_last (B, num_neurons)
      encode:   current (F_in,)  numpy      → spikes (num_neurons, time_steps) numpy, membrane numpy
    """

    def __init__(
        self,
        num_neurons: int = DEFAULT_ENTITY_DIM,
        tau: float = 20.0,
        threshold: float = 0.5,
        dt: float = 1.0,
        refractory_period: float = 5.0,
        time_steps: int = 16,
        input_dim: Optional[int] = None,
        beta: float = 10.0,
    ):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name="SNNEncoder")
        self.num_neurons = int(num_neurons)
        self.time_steps = int(time_steps)
        self.tau = float(tau)
        self.threshold = float(threshold)
        self.dt = float(dt)
        self.refractory_period = float(refractory_period)
        self.beta = float(beta)
        # decay 因子 = exp(-dt/tau)，与 LIFNeuronArray 保持数值一致
        self._decay = float(np.exp(-self.dt / max(self.tau, 1e-6)))

        # 可训练输入投影：把任意维度输入映射到 num_neurons（初始化为恒等近似，与旧版 pad/trunc 行为一致）
        in_dim = input_dim if input_dim is not None else self.num_neurons
        self.input_proj = nn.Linear(in_dim, self.num_neurons, bias=True)
        nn.init.eye_(
            self.input_proj.weight[
                : min(in_dim, self.num_neurons), : min(in_dim, self.num_neurons)
            ]
        )
        nn.init.zeros_(self.input_proj.bias)

    # ── forward: torch 路径，可反传 ──
    def forward(self, current, state=None):
        """
        Args:
            current:  (B, F_in) torch.Tensor / numpy / list   电流向量（batch 可选）
            state:    (membrane, refractory) 可选；None → 从零初始化
        Returns:
            spikes:    (B, num_neurons, time_steps)  torch tensor（可反传）
            membrane:  (B, num_neurons, time_steps)  torch tensor（各步膜电位）
        """
        # ── 优雅降级：surrogate/torch 不可用时退化为纯阶跃（梯度=0，但不 crash）──
        use_surrogate = _SURROGATE_OK and _ssa is not None

        if not isinstance(current, torch.Tensor):
            current = torch.tensor(
                np.asarray(current, dtype=np.float32), dtype=torch.float32
            )
        current = current.to(dtype=torch.float32)
        if current.dim() == 1:
            current = current.unsqueeze(0)  # (F,) → (1, F)
        B = current.shape[0]

        # 输入投影（可训练）：(B, F_in) → (B, num_neurons)
        I = self.input_proj(current)  # (B, N)

        # 初始状态
        if state is None:
            mem = torch.zeros(B, self.num_neurons, dtype=I.dtype, device=I.device)
            refr = torch.zeros(B, self.num_neurons, dtype=I.dtype, device=I.device)
        else:
            mem_s, refr_s = state
            mem = torch.as_tensor(mem_s, dtype=I.dtype, device=I.device)
            refr = torch.as_tensor(refr_s, dtype=I.dtype, device=I.device)

        spike_seq: list = []
        mem_seq: list = []
        thr = self.threshold
        decay = self._decay
        refr_period = float(self.refractory_period)
        for _t in range(self.time_steps):
            # 1) 膜电位累积（含不应期屏蔽）
            in_refr = (refr > 0.0).to(I.dtype)
            mem = decay * mem + I * (1.0 - in_refr)
            # 2) 脉冲发放
            if use_surrogate:
                spk = _ssa(mem, threshold=thr, beta=self.beta)  # 替代梯度：可反传
            else:
                spk = ((mem - thr) >= 0.0).to(I.dtype)  # 降级：纯阶跃（梯度=0）
            # 3) reset：hard reset（(1-spk)*mem + reset*spk）；reset=0 等价于 mem *= (1-spk)
            mem = mem * (1.0 - spk)
            # 4) 不应期更新（与 LIFNeuronArray 一致：先减 dt → clamp ≥0 → 再加 spike*period）
            refr = refr - self.dt
            refr = torch.clamp(refr, min=0.0)
            refr = refr + spk.detach() * refr_period
            spike_seq.append(spk.unsqueeze(-1))
            mem_seq.append(mem.unsqueeze(-1))

        spikes_T = torch.cat(spike_seq, dim=-1)  # (B, N, T)
        membrane_T = torch.cat(mem_seq, dim=-1)  # (B, N, T)
        return spikes_T, membrane_T

    # ── encode: 旧 numpy 接口，向后兼容 ──
    def encode(self, input_current: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cur_np = np.asarray(input_current, dtype=np.float32).ravel()
        with torch.no_grad():  # encode() 纯推理，不建图
            spks, mems = self.forward(cur_np.reshape(1, -1))
        spikes_np = spks.squeeze(0).detach().cpu().numpy().astype(np.float32)
        membrane_np = mems.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return spikes_np, membrane_np

    def reset(self):
        # forward 内无持久状态（每调用从 state 或 0 开始）；保留空实现兼容旧调用方
        pass


# ═══════════════════════════════════════════════════════════
# 3. SNNDecoder — 液态状态 → 脉冲 → 发放率 → 认知更新量
# ═══════════════════════════════════════════════════════════


class SNNDecoder(nn.Module, BaseModule):  # type: ignore[misc,valid-type]
    """
    SNN解码器: 液态神经网络的状态 → 输入电流 → LIF → 发放率 → 认知更新

    [P0-3b 2026-08-01 改造]
      - 继承 nn.Module，引入可训练 state_proj（液态状态→电流空间）+ out_proj（发放率→认知更新量）
      - forward() 走 torch 张量 + 统一 surrogate_spike_apply，支持 autograd
      - decode() 保留 numpy 旧接口，内部 forward(torch.no_grad) 转 numpy，100% 向后兼容
      - 去除 with torch.no_grad()，保证解码路径梯度不被切断

    解码流程（与旧版数值等价）:
      1. 液态状态 X(t) → z-score → state_proj → 电流向量（正方向驱动）
      2. LIF神经元接收电流 → 发放脉冲（surrogate gradient）
      3. 发放率: firing_rate_i = Σ_t spike_i(t) / T
      4. 认知更新: delta = α * out_proj(firing_rate) * sign(X_i) 保留方向

    维度显式公式（经验 #1289217）:
      forward:  state (B, F_in)          → (spikes (B,N,T), firing_rate (B,N), cognitive_delta (B,N))
      decode:   state (F_in,)  numpy     → (spikes_np (N,T), firing_rate (N,), cognitive_delta (N,))
    """

    def __init__(
        self,
        num_neurons: int = DEFAULT_ENTITY_DIM,
        tau: float = 15.0,
        threshold: float = 0.4,
        dt: float = 1.0,
        time_steps: int = 12,
        alpha: float = 0.15,
        input_dim: Optional[int] = None,
        beta: float = 10.0,
    ):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name="SNNDecoder")
        self.num_neurons = int(num_neurons)
        self.time_steps = int(time_steps)
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.threshold = float(threshold)
        self.dt = float(dt)
        self.beta = float(beta)
        self._decay = float(np.exp(-self.dt / max(self.tau, 1e-6)))
        self._refr_period = 3.0  # 与旧版 refractory_period=3.0 保持一致

        # 可训练投影：液态状态 → LIF 输入空间（旧版 z-score 近似 + 1.5 放大）
        # 初始化为 1.5×恒等矩阵：每个神经元接收对应的 z-score 分量（而非求和→≈0）
        in_dim = input_dim if input_dim is not None else self.num_neurons
        self.state_proj = nn.Linear(in_dim, self.num_neurons, bias=True)
        nn.init.zeros_(self.state_proj.weight)
        for _i in range(min(in_dim, self.num_neurons)):
            self.state_proj.weight.data[_i, _i] = 1.5
        nn.init.zeros_(self.state_proj.bias)
        # 可训练读出投影：发放率 → 认知更新量（初始化为恒等近似，方向通过 sign(X_i) 保留）
        self.out_proj = nn.Linear(self.num_neurons, self.num_neurons, bias=True)
        nn.init.eye_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    # ── forward: torch 路径，可反传 ──
    def forward(self, state, state_sign=None):
        """
        Args:
            state:      (B, F_in) 液态状态张量 / numpy / list
            state_sign: (B, F_in) 可选，方向符号；None → 从 state 计算 sign，保证数值稳定
        Returns:
            spikes:         (B, num_neurons, time_steps)
            firing_rate:    (B, num_neurons)  ∈ [0,1]
            cognitive_delta:(B, num_neurons)  带方向的认知更新量
        """
        use_surrogate = _SURROGATE_OK and _ssa is not None

        if not isinstance(state, torch.Tensor):
            state = torch.tensor(
                np.asarray(state, dtype=np.float32), dtype=torch.float32
            )
        state = state.to(dtype=torch.float32)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        B = state.shape[0]

        # ── Step 1: z-score 标准化（per-sample），保留方向信息 ──
        s_mean = state.mean(dim=1, keepdim=True)  # (B, 1)
        s_std = state.std(dim=1, keepdim=True, unbiased=False) + 1e-8  # (B, 1)
        state_z = (state - s_mean) / s_std  # (B, F_in)
        if state_sign is None:
            state_sign_out = torch.sign(
                state_z.detach()
            )  # (B, F_in)  detach：方向是不可导图分支（纯符号）
        else:
            if not isinstance(state_sign, torch.Tensor):
                state_sign = torch.tensor(
                    np.asarray(state_sign, dtype=np.float32),
                    dtype=torch.float32,
                    device=state.device,
                )
            state_sign_out = state_sign.to(dtype=state.dtype, device=state.device)
        # sign 对齐到 num_neurons：pad/trunc
        sign_N = torch.zeros(
            B, self.num_neurons, dtype=state.dtype, device=state.device
        )
        take = min(state_sign_out.shape[1], self.num_neurons)
        sign_N[:, :take] = state_sign_out[:, :take]

        # ── Step 2: state_proj → 电流（正方向驱动）+ clamp ≥ 0
        I_raw = self.state_proj(state_z)  # (B, N)
        I = torch.clamp(I_raw, min=0.0)  # (B, N) 正电流驱动

        # ── Step 3: LIF 脉冲发放（surrogate gradient）
        mem = torch.zeros(B, self.num_neurons, dtype=state.dtype, device=state.device)
        refr = torch.zeros(B, self.num_neurons, dtype=state.dtype, device=state.device)
        spike_seq: list = []
        thr = self.threshold
        decay = self._decay
        refr_period = float(self._refr_period)
        for _t in range(self.time_steps):
            in_refr = (refr > 0.0).to(state.dtype)
            mem = decay * mem + I * (1.0 - in_refr)
            if use_surrogate:
                spk = _ssa(mem, threshold=thr, beta=self.beta)
            else:
                spk = ((mem - thr) >= 0.0).to(state.dtype)
            mem = mem * (1.0 - spk)
            refr = refr - self.dt
            refr = torch.clamp(refr, min=0.0)
            refr = refr + spk.detach() * refr_period
            spike_seq.append(spk.unsqueeze(-1))
        spikes_T = torch.cat(spike_seq, dim=-1)  # (B, N, T)

        # ── Step 4: 发放率 + out_proj + sign 方向 → 认知更新量
        firing_rate = spikes_T.mean(dim=-1)  # (B, N)  ∈ [0, 1]
        fr_projected = self.out_proj(firing_rate)  # (B, N)  可训练读出
        # 认知更新：α × projected_fr × sign(state_z)
        cognitive_delta = self.alpha * fr_projected * sign_N  # (B, N)

        return spikes_T, firing_rate, cognitive_delta

    # ── decode: 旧 numpy 接口，向后兼容 ──
    def decode(
        self, liquid_state_vector: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        state_np = np.asarray(liquid_state_vector, dtype=np.float32).ravel()
        with torch.no_grad():
            spks, fr, cog_d = self.forward(state_np.reshape(1, -1))
        spikes_np = spks.squeeze(0).detach().cpu().numpy().astype(np.float32)
        firing_rate_np = fr.squeeze(0).detach().cpu().numpy().astype(np.float32)
        cog_d_np = cog_d.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return spikes_np, firing_rate_np, cog_d_np

    def reset(self):
        # forward 内无持久状态；保留空实现兼容旧调用方
        pass
