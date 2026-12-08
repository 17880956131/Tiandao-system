# -*- coding: utf-8 -*-
"""
脑流体双脉冲架构 — P168 代码长度治理提取

从 orchestrator.py 提取：
  - SNNInputEncoder / SNNOutputDecoder / PulseFeedbackLoop
  - DualPulseCognitiveArchitecture / create_dual_pulse_architecture / demo_dual_pulse_loop
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base.base.module.module import BaseModule
from common.L4_1_models.liquid import (
    DEFAULT_ENTITY_DIM, DEFAULT_STATE_DIM, DEFAULT_RELATION_DIM,
)

logger = logging.getLogger("BrainFluidOrchestrator")


class SNNInputEncoder(nn.Module, BaseModule):  # type: ignore[misc,valid-type]
    """
    输入脉冲编码层 (SNN_1) — 置于认知矩阵上层外侧  [DEPRECATED，推荐使用 SNNEncoder]

    [P0-3c 改造] forward() 走 torch 路径，保留种群编码逻辑 + surrogate gradient。
    """

    def __init__(self, input_dim: int = 128, pop_size: int = 4,
                 entity_dim: int = DEFAULT_ENTITY_DIM,
                 tau: float = 20.0, threshold: float = 0.5,
                 time_steps: int = 12, gain: float = 3.0,
                 beta: float = 10.0):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='SNNInputEncoder')
        self.input_dim = int(input_dim)
        self.pop_size = int(pop_size)
        self.entity_dim = int(entity_dim)
        self.total_neurons = self.entity_dim
        self._time_steps = int(time_steps)
        self._gain = float(gain)
        self.threshold = float(threshold)
        self.beta = float(beta)
        self._decay = float(np.exp(-1.0 / max(float(tau), 1e-6)))
        self._refr_period = 3.0

        # 种群编码：偏好中心（固定 buffer，不训练）
        centers = np.linspace(-2.0, 2.0, self.pop_size, dtype=np.float32)
        self.register_buffer('_pref_centers', torch.from_numpy(centers))
        self._pref_width = 1.0 / max(self.pop_size, 1)

        # 可训练读出：种群编码后的发放率 → entity_dim 空间（补充旧版用 idx%entity_dim 的近似）
        self.pop_proj = nn.Linear(max(self.input_dim * self.pop_size, 1), self.entity_dim, bias=True)
        nn.init.zeros_(self.pop_proj.bias)

    # ── forward: torch 路径（种群编码 + surrogate LIF）──
    def forward(self, x):
        """
        Args:
            x: (B, input_dim) torch.Tensor / numpy  感知特征
        Returns:
            spikes:       (B, entity_dim, time_steps)
            membrane:     (B, entity_dim, time_steps)
            spike_sum:    (B, entity_dim)  各神经元时间维度发放总数
        """
        use_surrogate = _SURROGATE_OK and _ssa is not None
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(np.asarray(x, dtype=np.float32), dtype=torch.float32)
        x = x.to(dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B, D = x.shape
        D_eff = min(D, self.input_dim)

        # ── Step 1: 种群编码（exp(-0.5*dist²)），产出 (B, input_dim*pop_size)
        pop_feats = []
        for j in range(self.pop_size):
            mu_j = self._pref_centers[j]  # scalar
            dist_j = (x[:, :D_eff] - mu_j) / max(self._pref_width, 0.01)
            rate_j = self._gain * torch.exp(-0.5 * dist_j * dist_j)
            # 补到 input_dim
            pad = torch.zeros(B, self.input_dim - D_eff, dtype=x.dtype, device=x.device)
            full_j = torch.cat([rate_j, pad], dim=1)  # (B, input_dim)
            pop_feats.append(full_j)
        pop_concat = torch.cat(pop_feats, dim=1)   # (B, input_dim * pop_size)

        # ── Step 2: pop_proj → entity_dim 电流 + clamp ≥ 0（替代旧版 idx%entity_dim 的叠加）
        I = self.pop_proj(pop_concat)             # (B, entity_dim)
        I = torch.clamp(I, min=0.0, max=5.0)

        # ── Step 3: 时域扩展（每步相同输入 + 微小噪声注入，旧版等价）
        noise = (torch.rand_like(I.unsqueeze(-1).expand(-1, -1, self._time_steps)) * 0.02
                 if self.training else 0.0)

        mem = torch.zeros(B, self.entity_dim, dtype=x.dtype, device=x.device)
        refr = torch.zeros(B, self.entity_dim, dtype=x.dtype, device=x.device)
        spike_seq: list = []
        mem_seq: list = []
        thr = self.threshold
        decay = self._decay
        refr_period = self._refr_period
        for t in range(self._time_steps):
            I_t = I + (noise[..., t] if isinstance(noise, torch.Tensor) else 0.0)
            in_refr = (refr > 0.0).to(x.dtype)
            mem = decay * mem + I_t * (1.0 - in_refr)
            if use_surrogate:
                spk = _ssa(mem, threshold=thr, beta=self.beta)
            else:
                spk = ((mem - thr) >= 0.0).to(x.dtype)
            mem = mem * (1.0 - spk)
            refr = refr - 1.0
            refr = torch.clamp(refr, min=0.0)
            refr = refr + spk.detach() * refr_period
            spike_seq.append(spk.unsqueeze(-1))
            mem_seq.append(mem.unsqueeze(-1))

        spikes_T = torch.cat(spike_seq, dim=-1)
        membrane_T = torch.cat(mem_seq, dim=-1)
        spike_sum = spikes_T.sum(dim=-1)
        return spikes_T, membrane_T, spike_sum

    # ── encode: 旧 numpy 接口，向后兼容 ──
    def encode(self, sensory_input: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_np = np.asarray(sensory_input, dtype=np.float32).ravel()
        with torch.no_grad():
            spks, mems, sums = self.forward(x_np.reshape(1, -1))
        return (
            spks.squeeze(0).detach().cpu().numpy().astype(np.float32),
            mems.squeeze(0).detach().cpu().numpy().astype(np.float32),
            sums.squeeze(0).detach().cpu().numpy().astype(np.float32),
        )

    def reset(self):
        # forward 无状态持久化；保留兼容
        pass


# ═══════════════════════════════════════════════════════════
# 7. SNNOutputDecoder — 下层认知状态→脉冲→连续控制信号
# ═══════════════════════════════════════════════════════════

# DEPRECATED: SNNOutputDecoder 与 SNNDecoder（本文件上方 #3 节）功能重复，均为 SNN 解码器。
# 优化决策：SNN 接线图优化（编码器/解码器双份 — SNNDecoder/SNNOutputDecoder 完全重复）
# 新代码请使用本文件的 SNNDecoder（发放率解码，更通用）。
# 计划删除时间：v5.0.0 之后评估移除
#
# [P0-3c 2026-08-01 改造]  废弃类依然修复：去 no_grad、加 nn.Module 继承 + forward()，
# 保证仍在调用此废弃类的旧代码的梯度流不被切断（硬约束 L12）。
class SNNOutputDecoder(nn.Module, BaseModule):  # type: ignore[misc,valid-type]
    """
    输出脉冲解码层 (SNN_3) — 置于认知矩阵下层外侧  [DEPRECATED，推荐使用 SNNDecoder]

    [P0-3c 改造] forward() 走 torch 路径，W_out/b_out 改 nn.Parameter，支持 autograd。
    """

    def __init__(self, entity_dim: int = DEFAULT_ENTITY_DIM,
                 output_dim: int = 32,
                 tau: float = 15.0, threshold: float = 0.4,
                 time_steps: int = 12,
                 beta: float = 10.0):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='SNNOutputDecoder')
        self.entity_dim = int(entity_dim)
        self.output_dim = int(output_dim)
        self._time_steps = int(time_steps)
        self.threshold = float(threshold)
        self.beta = float(beta)
        self._decay = float(np.exp(-1.0 / max(float(tau), 1e-6)))
        self._refr_period = 3.0

        # W_out/b_out 改为 nn.Parameter（可训练，支持 autograd）
        self.W_out = nn.Parameter(torch.randn(self.output_dim, self.entity_dim) * 0.1)
        self.b_out = nn.Parameter(torch.zeros(self.output_dim))

    def forward(self, cognitive_state):
        """
        Args:
            cognitive_state: (B, entity_dim) torch.Tensor / numpy  下层认知状态
        Returns:
            spikes:      (B, entity_dim, time_steps)
            firing_rate: (B, entity_dim)
            action:      (B, output_dim)  连续控制信号（W_out @ fr + b_out，可反传）
        """
        use_surrogate = _SURROGATE_OK and _ssa is not None
        if not isinstance(cognitive_state, torch.Tensor):
            cognitive_state = torch.tensor(np.asarray(cognitive_state, dtype=np.float32), dtype=torch.float32)
        cs = cognitive_state.to(dtype=torch.float32)
        if cs.dim() == 1:
            cs = cs.unsqueeze(0)
        B = cs.shape[0]

        # 输入归一化（与旧版等价：abs / max(abs) × 3.0）
        cs_abs = torch.abs(cs)
        max_v = cs_abs.amax(dim=1, keepdim=True)
        denom = torch.where(max_v > 1e-6, max_v, torch.ones_like(max_v))
        state_scaled = (cs / denom) * 3.0
        I = torch.abs(state_scaled)  # (B, entity_dim)  正电流驱动

        # LIF 脉冲发放（surrogate gradient）
        mem = torch.zeros(B, self.entity_dim, dtype=cs.dtype, device=cs.device)
        refr = torch.zeros(B, self.entity_dim, dtype=cs.dtype, device=cs.device)
        spike_seq: list = []
        thr = self.threshold
        decay = self._decay
        refr_period = self._refr_period
        for _t in range(self._time_steps):
            in_refr = (refr > 0.0).to(cs.dtype)
            mem = decay * mem + I * (1.0 - in_refr)
            if use_surrogate:
                spk = _ssa(mem, threshold=thr, beta=self.beta)
            else:
                spk = ((mem - thr) >= 0.0).to(cs.dtype)
            mem = mem * (1.0 - spk)
            refr = refr - 1.0
            refr = torch.clamp(refr, min=0.0)
            refr = refr + spk.detach() * refr_period
            spike_seq.append(spk.unsqueeze(-1))
        spikes_T = torch.cat(spike_seq, dim=-1)          # (B, N, T)
        firing_rate = spikes_T.mean(dim=-1)               # (B, N)
        # 线性读出（W_out 为 Parameter，可反传）
        action = firing_rate @ self.W_out.T + self.b_out  # (B, O)
        return spikes_T, firing_rate, action

    # ── decode: 旧 numpy 接口，向后兼容 ──
    def decode(self, cognitive_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cs_np = np.asarray(cognitive_state, dtype=np.float32).ravel()
        with torch.no_grad():
            spks, fr, act = self.forward(cs_np.reshape(1, -1))
        return (
            spks.squeeze(0).detach().cpu().numpy().astype(np.float32),
            fr.squeeze(0).detach().cpu().numpy().astype(np.float32),
            act.squeeze(0).detach().cpu().numpy().astype(np.float32),
        )

    def reset(self):
        pass


# ═══════════════════════════════════════════════════════════
# 8. PulseFeedbackLoop — 上层↔下层 双向脉冲反馈
# ═══════════════════════════════════════════════════════════

class PulseFeedbackLoop(BaseModule):
    """
    双向脉冲反馈回路

    [P444] 未接线（研究原型）：本类仅被 DualPulseCognitiveArchitecture 内部持有，
    全工程无引擎/训练器消费 DualPulseCognitiveArchitecture（create_dual_pulse_architecture
    仅在 orchestrator.py 做 noqa re-export，唯一入口是 demo_dual_pulse_loop）。
    现状：tick() 中 feedback.step() 算出的 modulation 是 numpy 标量，仅折算进 energy
    标量开销，从不回写/门控 upper 或 lower 层状态；forward() 训练通道（autograd 主路径）
    完全不调用本类。即"下层脉冲→调制上层输入敏感度"目前只是声称，未接线。
    设计若要落地，需把有状态 numpy deque 调制接入 torch batch 主路径并广播门控 upper_post，
    当前保持行为不变，仅在此标注，避免误读为已生效的双向调制。

    连接上层 SNN_1 和下层 SNN_3 的脉冲流:
      - 前馈:  上层脉冲 → 频率调制 → 注入液态桥(增强/抑制)
      - 反馈:  下层脉冲 → 经延迟 → 调制上层输入敏感度

    频率调制:
      mod_signal = α × f_up(t) + β × f_down(t) + γ × (f_up - f_down)
      其中 f_up/f_down 是上下层的发放率

    模拟皮层-丘脑-皮层回路:
      上层(概念层) ⟷ 下层(行动层) 通过脉冲时序相互调制
    """

    def __init__(self, entity_dim: int = DEFAULT_ENTITY_DIM,
                 alpha: float = 0.3, beta: float = 0.2, gamma: float = 0.1,
                 delay_steps: int = 3):
        self.entity_dim = entity_dim
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delay_steps = delay_steps

        self._up_history: deque = deque(maxlen=delay_steps + 1)
        self._down_history: deque = deque(maxlen=delay_steps + 1)
        self._mod_history: deque = deque(maxlen=100)

    def step(self, up_spikes: np.ndarray, down_spikes: np.ndarray) -> Dict[str, Any]:
        up_rate = np.mean(np.asarray(up_spikes, dtype=np.float32).ravel())
        down_rate = np.mean(np.asarray(down_spikes, dtype=np.float32).ravel())

        self._up_history.append(up_rate)
        self._down_history.append(down_rate)

        delayed_up = self._up_history[0] if self._up_history else up_rate
        delayed_down = self._down_history[0] if self._down_history else down_rate

        modulation = (
            self.alpha * up_rate
            + self.beta * down_rate
            + self.gamma * (delayed_up - delayed_down)
        )
        self._mod_history.append(modulation)

        coherence = 1.0 - abs(up_rate - down_rate) / max(up_rate + down_rate, 1e-6)

        if len(self._mod_history) >= 10:
            mod_std = float(np.std(list(self._mod_history)))
            mod_stable = mod_std < 0.1
        else:
            mod_stable = False

        return {
            "up_rate": float(up_rate),
            "down_rate": float(down_rate),
            "modulation": float(modulation),
            "coherence": float(coherence),
            "stable": mod_stable,
            "delayed_up": float(delayed_up),
            "delayed_down": float(delayed_down),
        }

    def reset(self):
        self._up_history.clear()
        self._down_history.clear()
        self._mod_history.clear()


# ═══════════════════════════════════════════════════════════
# 9. DualPulseCognitiveArchitecture — 五层+双向反馈总控
# ═══════════════════════════════════════════════════════════

class DualPulseCognitiveArchitecture(nn.Module, BaseModule):  # type: ignore[misc,valid-type]
    """
    双向脉冲驱动认知架构  [P0-3d 2026-08-01 改造]

    完整五层串联:
      SNN_1(输入编码) → 上层认知 → LNN(液桥/调制) → 下层认知 → SNN_3(输出解码)
         ↑                                                        │
         └────────── PulseFeedbackLoop (双向脉冲反馈) ────────────┘

    改造要点（硬约束 L12：梯度流贯穿）:
      - 继承 nn.Module；cognitive_upper / cognitive_lower 用 buffer 存（可 detach 后 numpy 推理）
      - 新增 forward(sensory_input) → (action, cognitive_delta)：全 torch 路径，autograd 图连续
      - tick() 调用 forward(torch.no_grad) 并包装 numpy 字段；保留旧返回 100% 兼容
      - SNN_1 / SNN_3 已改 forward → 可反传；LNN liquid_bridge 走 STDP 局部学习（不进全局 autograd，符合边界 §2.3）
    """

    def __init__(
        self,
        input_dim: int = 128,
        output_dim: int = 32,
        entity_dim: int = DEFAULT_ENTITY_DIM,
        state_dim: int = DEFAULT_STATE_DIM,
    ):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='DualPulseCognitiveArchitecture')
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.entity_dim = int(entity_dim)
        self.state_dim = int(state_dim)

        self.snn_input = SNNInputEncoder(
            input_dim=self.input_dim, entity_dim=self.entity_dim, time_steps=12,
        )
        # cognitive_upper / lower：用 buffer 存 torch 版，推理可 detach→numpy
        _upper0 = torch.zeros(self.entity_dim, self.state_dim, dtype=torch.float32)
        _lower0 = torch.zeros(self.entity_dim, self.state_dim, dtype=torch.float32)
        self.register_buffer('cognitive_upper', _upper0, persistent=False)
        self.register_buffer('cognitive_lower', _lower0, persistent=False)
        self._upper_np: np.ndarray = _upper0.numpy().copy()
        self._lower_np: np.ndarray = _lower0.numpy().copy()

        self.brain_fluid = BrainFluidOrchestrator(
            entity_dim=self.entity_dim, state_dim=self.state_dim,
        )
        self.snn_output = SNNOutputDecoder(
            entity_dim=self.entity_dim, output_dim=self.output_dim, time_steps=12,
        )
        self.feedback = PulseFeedbackLoop(entity_dim=self.entity_dim)

        self._action_buffer: deque = deque(maxlen=10)
        self._tick_count: int = 0
        self._history: deque = deque(maxlen=500)

    # ── forward: torch 路径，可反传（训练通道）──
    def forward(self, sensory_input):
        """
        Args:
            sensory_input: (B, input_dim) torch.Tensor / numpy  感知输入
        Returns:
            action:           (B, output_dim)  动作输出
            upper_state_post: (B, entity_dim, state_dim)  更新后上层认知状态
            lower_state_post: (B, entity_dim, state_dim)  更新后下层认知状态
            enc_spike_sum:    (B, entity_dim)   编码器脉冲总数
            dec_firing_rate:  (B, entity_dim)   解码器发放率
        """
        if not isinstance(sensory_input, torch.Tensor):
            sensory_input = torch.tensor(np.asarray(sensory_input, dtype=np.float32), dtype=torch.float32)
        x = sensory_input.to(dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B = x.shape[0]

        # ── Step 1: SNN_1 种群编码 → spikes / spike_sum（可反传）
        enc_spikes_T, _enc_mem_T, enc_spike_sum = self.snn_input(x)   # (B,N,T), _, (B,N)

        # ── Step 2: 上层认知更新（torch EMA；系数与旧 tick 保持一致）
        upper0 = self.cognitive_upper.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)  # (B,N,S)
        scale = (0.1 / max(self.entity_dim, 1)) * torch.ones(1, self.state_dim, device=x.device, dtype=x.dtype)
        enc_sum_expand = torch.abs(enc_spike_sum).unsqueeze(-1)        # (B,N,1)
        upper_post = upper0 * 0.95 + enc_sum_expand * scale            # (B,N,S)

        # ── Step 3: 上层频率谱（统计量，detach → brain_fluid.tick 走局部 STDP 不进全局 autograd）
        avg_upper = upper_post.detach().abs().mean(dim=-1)             # (B,N)
        d = self.entity_dim
        size_z = max(16, d)
        freq_batch = torch.zeros(B, size_z, device=x.device, dtype=x.dtype)
        freq_batch[:, :d] = avg_upper[:, :d]
        if d >= 4:
            freq_batch[:, 0] = avg_upper.mean(dim=1)
            freq_batch[:, 1] = avg_upper.std(dim=1, unbiased=False)
            freq_batch[:, 2] = avg_upper.amax(dim=1) - avg_upper.amin(dim=1)
            freq_batch[:, 3] = avg_upper.abs().median(dim=1)[0]
        freq_np = freq_batch.detach().cpu().numpy()  # → brain_fluid.tick 不进全局 autograd

        # ── Step 4: LNN 液态（LiquidBridge）— 纯 tick，局部 STDP，不打断 autograd 图（因为这里是 detach 前的频率）
        # 为了兼容 batch，我们对每个样本 tick 一次；时间开销可接受
        liquid_vecs: list = []
        for b in range(B):
            self.brain_fluid.tick(freq_input=freq_np[b])
            V_b = self.brain_fluid.liquid_bridge.membrane.V
            V_np = np.asarray(V_b, dtype=np.float32)
            if V_np.ndim > 1:
                lv_b = np.mean(V_np, axis=1).ravel()
            else:
                lv_b = V_np.ravel()
            if lv_b.size < self.entity_dim:
                pad = np.zeros(self.entity_dim, dtype=np.float32)
                pad[:lv_b.size] = lv_b
                lv_b = pad
            else:
                lv_b = lv_b[:self.entity_dim]
            liquid_vecs.append(lv_b)
        liquid_batch = torch.tensor(np.stack(liquid_vecs, axis=0), device=x.device, dtype=x.dtype)  # (B, N)

        # ── Step 5: 下层认知更新（torch EMA，数值与旧版一致）
        lower0 = self.cognitive_lower.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)
        liq_expand = torch.abs(liquid_batch).unsqueeze(-1)  # (B,N,1)
        lower_post = lower0 * 0.95 + liq_expand * 0.08       # (B,N,S)  0.93*A + 0.08*B + 0.02*A = 0.95*A + 0.08*B

        # ── Step 6: SNN_3 解码 → 动作（可反传，全 torch 路径）
        lower_mean = lower_post.mean(dim=-1)                 # (B,N)
        _dec_spikes, dec_firing_rate, action = self.snn_output(lower_mean)  # (B,N,T), (B,N), (B,O)

        return action, upper_post, lower_post, enc_spike_sum, dec_firing_rate

    # ── tick: 旧 numpy 接口，内部调用 forward(torch.no_grad) 后包装 DualPulseTick
    def tick(self, sensory_input: np.ndarray) -> DualPulseTick:
        self._tick_count += 1
        t0 = time.perf_counter()

        x_np = np.asarray(sensory_input, dtype=np.float32).ravel()
        with torch.no_grad():
            action_t, upper_t, lower_t, enc_sum_t, dec_fr_t = self.forward(x_np.reshape(1, -1))

        # 同步 buffer 与 numpy（推理保持状态连续）
        self.cognitive_upper.copy_(upper_t.squeeze(0))
        self.cognitive_lower.copy_(lower_t.squeeze(0))
        self._upper_np = self.cognitive_upper.detach().cpu().numpy().copy()
        self._lower_np = self.cognitive_lower.detach().cpu().numpy().copy()

        action = action_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        enc_spike_sum = enc_sum_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        dec_fr = dec_fr_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

        # 脉冲细节（旧返回字段；从 snn_input.encode 推理取得，保持与旧 tick 字段一致）
        enc_spikes, _enc_mem, _ = self.snn_input.encode(x_np)
        dec_spikes, _dec_fr2, _act2 = self.snn_output.decode(self._lower_np.mean(axis=1))

        self._action_buffer.append(action)
        fb = self.feedback.step(enc_spike_sum, dec_fr)

        energy = float(
            np.sum(enc_spike_sum) * 0.1
            + np.abs(self._upper_np).sum() * 0.001
            + abs(fb["modulation"]) * 10.0
            + np.sum(dec_fr) * 0.1
        )

        liquid_full = self.brain_fluid.get_liquid_state()
        tick_result = DualPulseTick(
            tick_id=self._tick_count,
            timestamp=time.time(),
            sensory_input=x_np,
            snn1_spikes=enc_spikes,
            upper_cognitive_state=self._upper_np.copy(),
            liquid_state=liquid_full,
            lower_cognitive_state=self._lower_np.copy(),
            snn3_spikes=dec_spikes,
            output_action=action,
            feedback=fb,
            total_spikes=int(np.sum(enc_spike_sum) + int(np.sum(dec_spikes))),
            energy=energy,
            metadata={
                "elapsed_ms": (time.perf_counter() - t0) * 1000,
            },
        )
        self._history.append(tick_result)
        return tick_result

    def _extract_upper_frequency(self) -> np.ndarray:
        d = self.entity_dim
        freq = np.zeros(max(16, d), dtype=np.float32)
        avg = np.mean(np.abs(self._upper_np), axis=1)
        freq[:d] = avg[:d]
        if d >= 4:
            freq[0] = float(np.mean(avg))
            freq[1] = float(np.std(avg))
            freq[2] = float(np.max(avg) - np.min(avg))
            freq[3] = float(np.median(np.abs(avg)))
        return freq

    def process_sequence(self, sensory_sequence: List[np.ndarray]) -> List[DualPulseTick]:
        return [self.tick(s) for s in sensory_sequence]

    def get_last_action(self) -> np.ndarray:
        return np.mean(np.array(list(self._action_buffer)), axis=0) if self._action_buffer else np.zeros(self.output_dim, dtype=np.float32)

    def reset(self):
        self._tick_count = 0
        self._history.clear()
        self.snn_input.reset()
        self.brain_fluid.reset()
        self.snn_output.reset()
        self.feedback.reset()
        _z_upper = np.zeros((self.entity_dim, self.state_dim), dtype=np.float32)
        _z_lower = np.zeros((self.entity_dim, self.state_dim), dtype=np.float32)
        self._upper_np = _z_upper.copy()
        self._lower_np = _z_lower.copy()
        self.cognitive_upper.copy_(torch.from_numpy(_z_upper))
        self.cognitive_lower.copy_(torch.from_numpy(_z_lower))

    def get_statistics(self) -> Dict[str, Any]:
        if not self._history:
            return {"tick_count": 0}

        recent = list(self._history)[-100:]
        return {
            "tick_count": self._tick_count,
            "input_dim": self.input_dim, "output_dim": self.output_dim,
            "entity_dim": self.entity_dim, "state_dim": self.state_dim,
            "recent_avg_total_spikes": float(np.mean([t.total_spikes for t in recent])),
            "recent_avg_energy": float(np.mean([t.energy for t in recent])),
            "recent_avg_coherence": float(np.mean([t.feedback.get("coherence", 0) for t in recent])),
            "recent_avg_modulation": float(np.mean([t.feedback.get("modulation", 0) for t in recent])),
            "recent_feedback_stable": float(np.mean([t.feedback.get("stable", False) for t in recent])),
            "brain_fluid": self.brain_fluid.get_statistics(),
        }

    def get_history(self, last_n: int = 50) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in list(self._history)[-last_n:]]


# ═══════════════════════════════════════════════════════════
# 10. 一键入口
# ═══════════════════════════════════════════════════════════

def create_dual_pulse_architecture(
    input_dim: int = 128,
    output_dim: int = 32,
    entity_dim: int = DEFAULT_ENTITY_DIM,
    state_dim: int = DEFAULT_STATE_DIM,
) -> DualPulseCognitiveArchitecture:
    return DualPulseCognitiveArchitecture(
        input_dim=input_dim, output_dim=output_dim,
        entity_dim=entity_dim, state_dim=state_dim,
    )


def demo_dual_pulse_loop(
    steps: int = 100,
    input_dim: int = 64,
) -> List[Dict[str, Any]]:
    arch = DualPulseCognitiveArchitecture(
        input_dim=input_dim, output_dim=16,
        entity_dim=32, state_dim=64,
    )
    results = []
    for step in range(steps):
        sense = np.sin(np.linspace(0, 2 * np.pi, input_dim) + step * 0.1).astype(np.float32) * 0.5 + 0.5
        tick = arch.tick(sense)
        results.append(tick.to_dict())
    return results


__all__ = [
]
