# -*- coding: utf-8 -*-
"""液态突触神经元层（Phase 10-补丁27 转正：补丁26 验证原型 → 全脑正式模块）

液态突触 = 短期可塑性（STP）液态化：突触有效性随前脉冲易化/静默恢复，
W_eff(t) = W_base ⊙ (1 + A·s(t))——同一感知不同节奏在突触级编码（频率/间隔维度）。
自适应 τ（LTC 公式移植）：τ(t) = softplus(W_tau·[x, V]) + τ_min——多时间尺度响应。

全脑定位（补丁27 瓶颈映射）：
  - sensory_input 感知时序层：SpikeTrain 静态 LIF 编码丢失节奏信息 → 液态层补"节奏维度"
  - encoding_cortex 时序皮层（预引）：snn_encoder/spiking_rnn 突触级时间动态
  - 可训练（替代梯度进 autograd）→ 感知时序进 e2e 训练

复用（零重造）：
  - surrogate_spike_apply（snn/surrogate_gradient.py 替代梯度）
  - τ 公式（research/liquid/neuron.py LTC 移植）
  - BaseNeuron 基类（L3 base/neuron/neuron.py）

L8 降级：配置关闭/异常 → 跳过（调用方回退原时间平均池化），不 crash。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# [P420 T3] 统一训练接口（P145：train_step 返回 TrainStepResult，引擎统一调度）
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger(__name__)


class LiquidSynapse(nn.Module):
    """液态突触：有效性随时间/前脉冲演化（STP 液态化）

    s(t) = s(t-1)·decay_stp + spike_pre·(1 - s(t-1))·facilitation
    W_eff(t) = W_base ⊙ (1 + amplitude·s(t))   —— 无脉冲时退化为静态 W_base

    生长（P59-A 生产接线，默认关闭 L8 降级）：growth_enabled=False 时行为与原实现
    逐行一致（mask 全 1、无生长分支）；开启时静默突触(掩码0)随高频激活点亮——
    连接数动态增长（P58 机制 6/6 验证后落地生产）。
    """

    def __init__(self, in_f: int, out_f: int, decay_stp: float = 0.95,
                 facilitation: float = 0.3, amplitude: float = 0.5,
                 amp_init: float = 0.3, growth_enabled: bool = False,
                 alpha: float = 0.25, growth_threshold: float = 0.6,
                 auto_apply: bool = True, learn_threshold: bool = False,
                 th_init: float = 0.685, tau: float = 0.1,
                 delta_enabled: bool = False, delta_beta: float = 0.1,
                 delta_decay: float = 1.0,
                 delta_write_enabled: bool = False,
                 addr_port_enabled: bool = False):
        super().__init__()
        self.in_f = max(1, int(in_f))
        self.out_f = max(1, int(out_f))
        self.decay_stp = float(decay_stp)
        self.facilitation = float(facilitation)
        self.amplitude = float(amplitude)
        self.amp_init = float(amp_init)
        self.growth_enabled = bool(growth_enabled)
        self.alpha = float(alpha)
        self.growth_threshold = float(growth_threshold)
        # [P107] Delta Rule 状态记忆（Qwen3.5 GatedDeltaNet 借鉴，默认关闭零回归）：
        # 记忆状态矩阵 S_mem 独立于突触权重 W_base——记忆写入/检索与突触有效性解耦。
        # delta_enabled=False 时 S_mem 恒零、无记忆分支（行为与原实现完全一致）。
        self.delta_enabled = bool(delta_enabled)
        self.delta_beta = float(delta_beta)
        self.delta_decay = float(delta_decay)
        # [P987 步骤1] 真实写入开关：False（默认）→ delta_write 不在活路径被调用，
        # S_mem 保持恒零=零回归；True → 前向路径真实执行记忆写入。
        self.delta_write_enabled = bool(delta_write_enabled)
        # [P987 步骤4] 地址式读写口开关：False（默认）→ addr_write/addr_read 空操作。
        self.addr_port_enabled = bool(addr_port_enabled)
        # auto_apply=True：forward 内立即应用生长（单步/推理场景，P59-A/P60 兼容）；
        # auto_apply=False：仅记录 pending，由调用方在 backward 后调 apply_growth()
        # （多步循环训练场景——避免 inplace 修改 W_base 破坏前步计算图）
        self.auto_apply = bool(auto_apply)
        self.W_base = nn.Parameter(torch.randn(self.out_f, self.in_f) * amp_init)
        self.register_buffer("s", torch.zeros(self.out_f, self.in_f))
        # 生长掩码：默认全 1（无生长时完全透明）；开启时随机点亮 alpha 比例，其余静默
        self.register_buffer("mask", torch.ones(self.out_f, self.in_f))
        # [P107] Delta 状态记忆矩阵（初始零：无记忆 = 无影响；写入/检索由 delta_write/read）
        self.register_buffer("S_mem", torch.zeros(self.out_f, self.in_f))
        # [P66] 可学习生长判据（软掩码松弛，默认关闭零回归）：θ buffer + W_base 全活
        self.learn_threshold = bool(learn_threshold)
        self.tau = float(tau)
        if self.learn_threshold:
            self.register_buffer("theta", torch.tensor(float(th_init)))
        if self.growth_enabled:
            total = self.out_f * self.in_f
            n_light = max(1, int(alpha * total))
            n_silent = max(0, total - n_light)
            idx = torch.randperm(total)[:n_silent]
            flat = self.mask.view(-1)
            flat[idx] = 0.0                    # 其余静默（保留 n_light 个点亮）
            if not self.learn_threshold:
                self.W_base.data *= self.mask  # 硬阈值：静默位置权重归零（原行为）
            # learn_threshold：W_base 全活（软掩码门控≈0 贡献，免随机重初始化）
        # 可审计生长日志（点亮位置/时刻）
        self.growth_log = []
        self._step = 0
        self._pending = None

    def reset(self) -> None:
        # [P140-修复] 用重新赋值代替 zero_() inplace 操作，避免同一次训练步中
        # Integrator 被多次调用时，第二次 reset() 破坏第一次计算图
        self.s = torch.zeros_like(self.s)
        self._pending = None
        if self.delta_enabled:
            self.S_mem = torch.zeros_like(self.S_mem)

    # ── [P107] Delta Rule 状态记忆（Qwen3.5 GatedDeltaNet 借鉴） ──

    def delta_write(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """误差驱动记忆写入：S += β·(v − S·k)·kᵀ（Delta Rule，擦旧写新）

        S_t = S_{t-1}·(I − β·k·kᵀ) + β·v·kᵀ   （= 对记忆矩阵的梯度下降一步）
        - 预测误差 e = v − S·k：已有记忆与目标 v 的差距 → 擦除旧、写入新
        - β 控制写入强度（delta_beta）
        k: (in_f,) 记忆键；v: (out_f,) 记忆值。no_grad（状态记忆非可导权重，
        与 W_base 参数解耦；学习经训练循环驱动 β/数据分布）。
        """
        if not self.delta_enabled:
            return
        k = k.reshape(-1)
        v = v.reshape(-1)
        with torch.no_grad():
            pred = self.S_mem @ k                       # (out_f,) 当前记忆检索
            err = v - pred                              # 预测误差
            # [P987] out-of-place 计算 + 重新赋值（沿用 reset()/生长块 P140 安全模式），
            # 替代原 inplace *= / +=——避免版本号推进破坏活跃计算图。
            new_S = self.S_mem * self.delta_decay + self.delta_beta * torch.outer(err, k)
            self.S_mem = new_S

    def delta_read(self, k: torch.Tensor) -> Optional[torch.Tensor]:
        """记忆检索：S·k → (out_f,) 记忆读出（无记忆时返回 None）"""
        if not self.delta_enabled:
            return None
        k = k.reshape(-1)
        return self.S_mem @ k

    # ── [P987 步骤4] 地址式读写口（RAM 程序状态存储语义） ──

    def addr_write(self, addr: int, value: torch.Tensor) -> None:
        """[P987] 地址式写口：S_mem 视为线性地址空间，addr=行索引(out_f 维)。

        value: (in_f,) 行向量写入第 addr 行；标量则广播整行。out-of-place clone +
        重新赋值（P140 安全模式）。addr_port_enabled=False 时空操作（零回归）。
        """
        if not self.addr_port_enabled:
            return
        with torch.no_grad():
            row = value.reshape(-1).to(dtype=self.S_mem.dtype, device=self.S_mem.device)
            new_S = self.S_mem.clone()
            new_S[addr, : row.shape[0]] = row
            self.S_mem = new_S

    def addr_read(self, addr: int) -> Optional[torch.Tensor]:
        """[P987] 地址式读口：读第 addr 行 (in_f,)，detach+clone。关闭返回 None。"""
        if not self.addr_port_enabled:
            return None
        return self.S_mem[addr].detach().clone()

    def _apply_growth(self, grown: torch.Tensor) -> None:
        """应用生长（clone 后修改，记录日志）——[P140] 修复 inplace 破坏计算图"""
        if not bool(grown.any().item()):
            return
        n_grown = int(grown.sum().item())
        new_w = torch.randn(n_grown, device=self.W_base.device) * self.amp_init
        # [P140-修复] clone 后修改，避免 inplace 修改 W_base.data/mask 导致
        # backward "modified by an inplace operation"（forward 中有活跃图时调用）
        new_W = self.W_base.data.clone()
        new_W[grown] = new_w
        self.W_base.data = new_W
        new_mask = self.mask.clone()
        new_mask[grown] = 1.0
        self.mask = new_mask
        self.growth_log.append({"step": self._step, "n_grown": n_grown})
        self._step += 1

    def apply_growth(self) -> None:
        """训练场景：backward+step 之后应用延迟记录的生长（避免破坏计算图）"""
        if self._pending is not None:
            self._apply_growth(self._pending)
            self._pending = None

    def set_theta(self, value: float) -> None:
        """[P66] learn_threshold 模式：θ 损失探测更新（由训练循环/训练引擎驱动）"""
        if self.learn_threshold:
            self.theta.fill_(float(value))

    def harden(self) -> int:
        """[P66] learn_threshold 模式：gate>0.5 静默位硬化点亮（免随机重初始化）"""
        if not (self.learn_threshold and self.growth_enabled):
            return 0
        with torch.no_grad():
            gate = torch.sigmoid((self.s - self.theta) / self.tau)
            grown = (gate > 0.5) & (self.mask == 0.0)
            n = int(grown.sum().item())
            if n > 0:
                self.mask[grown] = 1.0
                self.growth_log.append({"step": self._step, "n_grown": n})
                self._step += 1
        return n

    def forward(self, x: torch.Tensor, pre_spike: torch.Tensor):
        """x: (in_f,) 突触整合输入；pre_spike: (in_f,) 前脉冲 0/1"""
        # [P140-根因修复] STP 状态用局部变量 s_old 参与 W_eff 计算，
        # self.s 更新为 s_new.detach()——避免同一次训练步中 Integrator 被多次
        # 调用时（主链e2e + ModalityAlignTrainer），第二次调用的状态更新破坏
        # 第一次计算图，导致 backward "modified by an inplace operation"。
        s_old = self.s
        s_new = (s_old * self.decay_stp +
                 pre_spike.view(1, -1) * (1.0 - s_old) * self.facilitation).detach()
        self.s = s_new
        if not self.growth_enabled:
            W_eff = self.W_base * (1.0 + self.amplitude * s_old)
        elif self.learn_threshold:
            # [P66] 可学习生长判据（软掩码松弛）：θ 门控平滑点亮，harden() 周期性硬化
            gate = torch.sigmoid((s_old - self.theta) / self.tau)
            eff = self.mask + (1.0 - self.mask) * gate
            W_eff = self.W_base * eff * (1.0 + self.amplitude * s_old)
        else:
            # 生长：STP 状态 s 超过阈值 且 仍静默 → 点亮新突触（生物树突棘形成类比）
            grown = (s_old > self.growth_threshold) & (self.mask == 0.0)
            if self.auto_apply:
                self._apply_growth(grown)
            elif bool(grown.any().item()):
                self._pending = grown
            # [P140] mask.detach()：mask 为 buffer（生长时 inplace 更新），detach 后
            # 其版本变化不影响计算图（mask 无需梯度，仅作门控）
            W_eff = self.W_base * self.mask.detach() * (1.0 + self.amplitude * s_old)
        syn_out = W_eff @ x
        out = syn_out
        if self.delta_enabled:
            # [TFT-01] 记忆读出 detach：S_mem 为程序状态记忆（非可导权重），以常量接入，
            # 梯度只经 W_eff 路径流动（避免状态更新版本号推进致 backward inplace 报错）。
            mem_out = (self.S_mem @ x).detach()
            out = out + mem_out
            # [P987 步骤1] 活路径真实写入（此前 delta_write 全仓零调用者=死路径）：
            # k=x（输入键），v=突触输出 syn_out（不含记忆反馈，避免循环误差）。
            # delta_write_enabled=False（默认）→ 不写入，S_mem 恒零=零回归。
            if self.delta_write_enabled:
                self.delta_write(k=x, v=syn_out)
        return out, W_eff


class LiquidSynapseLayer(nn.Module):
    """液态突触神经元层（向量化多神经元）：液态突触 + 自适应 τ + 替代梯度膜电位

    每输出神经元一条液态突触 + 独立自适应 τ。
    """

    def __init__(self, in_f: int, out_f: int, tau_base: float = 20.0,
                 tau_min: float = 2.0, dt: float = 0.1,
                 threshold: float = 1.0, beta: float = 10.0,
                 liquid: bool = True, decay_stp: float = 0.95,
                 facilitation: float = 0.3, amplitude: float = 0.5,
                 growth_enabled: bool = False, alpha: float = 0.25,
                 growth_threshold: float = 0.6, learn_threshold: bool = False,
                 th_init: float = 0.685, tau: float = 0.1,
                 delta_enabled: bool = False, delta_beta: float = 0.1,
                 delta_decay: float = 1.0,
                 delta_write_enabled: bool = False,
                 addr_port_enabled: bool = False):
        super().__init__()
        from common.L4_1_models.snn.surrogate_gradient import (
            surrogate_spike_apply,
        )
        self._spike_apply = surrogate_spike_apply
        self.in_f, self.out_f = max(1, int(in_f)), max(1, int(out_f))
        self.liquid = liquid
        self.synapse = LiquidSynapse(self.in_f, self.out_f,
                                     decay_stp=decay_stp,
                                     facilitation=facilitation,
                                     amplitude=amplitude,
                                     growth_enabled=growth_enabled,
                                     alpha=alpha,
                                     growth_threshold=growth_threshold,
                                     learn_threshold=learn_threshold,
                                     th_init=th_init,
                                     tau=tau,
                                     delta_enabled=delta_enabled,
                                     delta_beta=delta_beta,
                                     delta_decay=delta_decay,
                                     delta_write_enabled=delta_write_enabled,
                                     addr_port_enabled=addr_port_enabled)
        self.tau_net = nn.Linear(self.in_f + self.out_f, self.out_f)
        if not liquid:
            nn.init.zeros_(self.tau_net.weight)
            nn.init.zeros_(self.tau_net.bias)
        self.tau_base, self.tau_min, self.dt = tau_base, tau_min, dt
        self.threshold, self.beta = threshold, beta
        self.register_buffer("V", torch.zeros(self.out_f))

    def reset(self) -> None:
        self.synapse.reset()
        self.V.zero_()

    def forward(self, x: torch.Tensor, pre_spike: torch.Tensor):
        """x: (in_f,)；pre_spike: (in_f,) → (spike, tau, V_new)

        V_new 为带计算图的膜电位（连续+可反传）——供时序整合聚合；
        self.V 存储 detach 版本（生物状态不反传历史）。
        """
        # 1) 自适应 τ（液态；静态基线 τ 固定）
        tau_raw = self.tau_net(torch.cat([x, self.V]))
        tau = torch.log1p(torch.exp(tau_raw)) + self.tau_min
        tau = torch.clamp(tau, self.tau_min, 100.0)
        # 2) 液态突触整合
        syn_in, _w_eff = self.synapse(x, pre_spike)
        # 3) 膜电位积分 + 替代梯度脉冲 + soft reset
        V = (1.0 - self.dt / tau) * self.V + self.dt * syn_in
        spike = self._spike_apply(V, threshold=self.threshold, beta=self.beta)
        V_new = V - spike * self.threshold
        self.V = V_new.detach()
        return spike, tau, V_new


class LiquidSynapseTemporalIntegrator(BaseTrainableComponent):
    """感知时序整合：脉冲序列 (B,T,F) → 液态时序 → (B,F)

    在 SpikeTrain 输出与时间池化之间插入：逐时间步液态突触整合，
    节奏/间隔信息在突触级编码（时间平均池化丢失的时间维度）。
    """

    def __init__(self, in_f: int, tau_base: float = 20.0, tau_min: float = 2.0,
                 dt: float = 0.1, threshold: float = 1.0, beta: float = 10.0,
                 decay_stp: float = 0.95, facilitation: float = 0.3,
                 amplitude: float = 0.5, growth_enabled: bool = False,
                 alpha: float = 0.25, growth_threshold: float = 0.6,
                 learn_threshold: bool = False, th_init: float = 0.685,
                 tau: float = 0.1, delta_enabled: bool = False,
                 delta_beta: float = 0.1, delta_decay: float = 1.0,
                 infer_growth: bool = False,
                 delta_write_enabled: bool = False,
                 addr_port_enabled: bool = False):
        super().__init__()
        # [P420 2026-09-29] 推理期生长开关：默认 False（推理不点亮 W_base →
        # 同输入可复现）；True 时保留原 auto_apply 语义（forward 内点亮）。
        # 生长点亮应只在训练场景发生（引擎显式 apply_growth 驱动）。
        self.infer_growth = bool(infer_growth)
        # [P987] 向量化 T 循环是否真实执行 Delta 记忆写入（默认 False=零回归）
        self.delta_write_enabled = bool(delta_write_enabled)
        self.addr_port_enabled = bool(addr_port_enabled)
        self.layer = LiquidSynapseLayer(in_f, in_f, tau_base=tau_base,
                                        tau_min=tau_min, dt=dt,
                                        threshold=threshold, beta=beta,
                                        liquid=True, decay_stp=decay_stp,
                                        facilitation=facilitation,
                                        amplitude=amplitude,
                                        growth_enabled=growth_enabled,
                                        alpha=alpha,
                                        growth_threshold=growth_threshold,
                                        learn_threshold=learn_threshold,
                                        th_init=th_init,
                                        tau=tau,
                                        delta_enabled=delta_enabled,
                                        delta_beta=delta_beta,
                                        delta_decay=delta_decay,
                                        delta_write_enabled=delta_write_enabled,
                                        addr_port_enabled=addr_port_enabled)
        # [P420 T3] 预测编码头（惰性：按 layer.out_f 创建，驱动时序编码自监督训练）
        self._pred_head: Optional[nn.Linear] = None

    def get_component_name(self) -> str:
        """[P420 T3] TrainableComponent 协议：组件名"""
        return "liquid_synapse_temporal_integrator"

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """[P420 T3] 统一训练单步（预测编码自监督）

        感知脉冲序列 (B,T,F) → 液态时序整合 → (B,F) 特征 →
        预测编码头预测最后一帧 → MSE（有 grad_fn，驱动 growth/delta 参数学习）。

        输入键名（标准）：multi_source_inputs / waveform / latent_state / spk_seq，
        取第一个 3D 张量；无 3D 序列时返回零 loss（跳过该步，不编造数据）。
        """
        seq = None
        for key in ("multi_source_inputs", "waveform", "latent_state", "spk_seq"):
            v = batch.get(key)
            if v is not None and hasattr(v, "dim") and v.dim() == 3:
                seq = v
                break
        if seq is None:
            # 该步无感知序列：零 loss（引擎正常调度，不参与梯度）
            # [P714] requires_grad=True 保证 loss 有 grad_fn（此前无 grad_fn 致 backward "element 0 does not require grad"）
            zero = seq if seq is not None else torch.zeros(
                1, 1, 1, device=next(self.parameters()).device, requires_grad=True)
            z = zero.sum() * 0
            return TrainStepResult(loss=z, metrics={"loss": 0.0, "skipped": 1},
                                   auxiliary_losses={})
        feat = self.forward(seq)                      # (B, F)
        if feat is None:
            z = torch.zeros(1, device=seq.device, requires_grad=True).sum() * 0
            return TrainStepResult(loss=z, metrics={"loss": 0.0, "skipped": 1},
                                   auxiliary_losses={})
        out_f = self.layer.out_f
        if self._pred_head is None or self._pred_head.in_features != out_f:
            self._pred_head = nn.Linear(out_f, out_f).to(seq.device)
        pred = self._pred_head(feat)                  # (B, F) 预测最后一帧
        target = seq[:, -1].float()                   # (B, F)
        loss = F.mse_loss(pred, target)
        metrics = {
            "loss": float(loss.item()),
            "feat_norm": float(feat.detach().norm(dim=-1).mean().item()),
        }
        return TrainStepResult(loss=loss, metrics=metrics, auxiliary_losses={})

    def reset(self) -> None:
        self.layer.reset()

    def forward(self, spk_seq: torch.Tensor) -> Optional[torch.Tensor]:
        """spk_seq: (B, T, F) 脉冲序列 → (B, F) 液态时序整合特征（向量化）

        输出 = 各时间步膜电位 V_new（带 surrogate 梯度、连续）的时序聚合——
        感知时序可反传且保留节奏差异（V 状态 detach 仅用于存储）。

        [P420 优化 2026-09-29] 原实现 for b × for t 双重 Python 循环（80 样本 ×
        50 步 = 4000 次层调用）→ 张量化批处理：batch 维并行、时间步串行（递归
        本质），每步为 (B, F) 张量操作。语义与原实现逐行对齐：
        - STP：W_eff 用上一步 s_old（与 Layer.forward 一致），s_new 每步 detach
        - 生长：以 s_old 判据点亮共享突触（B=1 时与原实现严格等价；B>1 时
          跨样本 any 聚合点亮，为并行近似——顺序点亮语义仅存于原串行路径）
        - Delta 记忆：[P987] delta_write_enabled=False（默认）时 S_local 从注册 buffer
          syn.S_mem 初始化（reset 后恒零），mem_out 零贡献=零回归；True 时 T 循环真实
          执行批聚合 Delta 写入（out-of-place），循环末写回注册 buffer（状态真实落 RAM）。
          读出恒 detach（TFT-01：状态记忆不进训练图）。
        """
        if spk_seq.dim() != 3:
            return None
        B, T, F = spk_seq.shape
        if F != self.layer.in_f:
            return None
        layer = self.layer
        syn = layer.synapse
        dev, dtype = spk_seq.device, spk_seq.dtype
        V = torch.zeros(B, layer.out_f, device=dev, dtype=dtype)              # 膜电位
        s = torch.zeros(B, layer.out_f, layer.in_f, device=dev, dtype=dtype)  # STP 上一步状态
        # [P987 步骤2] 修遮蔽 bug：删除局部死影子 S_mem(B,out_f,in_f)（恒零、从不写入、
        # 从不回写注册 buffer）。运行态共享记忆 S_local(out_f,in_f) 直接从注册 buffer
        # syn.S_mem 初始化——状态真实落在注册 buffer（RAM 程序状态存储）。
        do_delta_write = bool(syn.delta_enabled and self.delta_write_enabled)
        S_local = syn.S_mem.detach().clone() if syn.delta_enabled else None
        step_vs = []
        for t in range(T):
            x_t = spk_seq[:, t]            # (B, in_f)
            # 1) 自适应 τ（液态；张量化）
            tau_raw = layer.tau_net(torch.cat([x_t, V], dim=-1))   # (B, out_f)
            tau = torch.log1p(torch.exp(tau_raw)) + layer.tau_min
            tau = torch.clamp(tau, layer.tau_min, 100.0)
            # 2) STP 短期可塑性：W_eff 用上一步 s_old，s_new 每步 detach
            s_old = s
            s = (s_old * syn.decay_stp +
                 x_t.unsqueeze(1) * (1.0 - s_old) * syn.facilitation).detach()
            # 生长点亮（learn_threshold=False 分支；推理期 infer_growth=False 不点亮）
            if (syn.growth_enabled and not syn.learn_threshold
                    and self.infer_growth):
                grown = ((s_old > syn.growth_threshold) & (syn.mask == 0.0))
                grown_any = grown.any(dim=0) if B > 1 else grown.squeeze(0)  # (out_f, in_f)
                if bool(grown_any.any().item()):
                    n = int(grown_any.sum().item())
                    with torch.no_grad():
                        new_W = syn.W_base.data.clone()
                        new_W[grown_any] = torch.randn(n, device=dev) * syn.amp_init
                        syn.W_base.data = new_W
                        new_mask = syn.mask.clone()
                        new_mask[grown_any] = 1.0
                        syn.mask = new_mask
            if not syn.growth_enabled:
                w_eff = syn.W_base * (1.0 + syn.amplitude * s_old)
            elif syn.learn_threshold:
                gate = torch.sigmoid((s_old - syn.theta) / syn.tau)
                eff = syn.mask + (1.0 - syn.mask) * gate
                w_eff = syn.W_base * eff * (1.0 + syn.amplitude * s_old)
            else:
                w_eff = (syn.W_base * syn.mask.detach() *
                         (1.0 + syn.amplitude * s_old))
            syn_in = torch.einsum("boi,bi->bo", w_eff, x_t)
            if S_local is not None:
                if do_delta_write:
                    # [P987 步骤1] 活路径真实写入（批聚合 Delta 更新）：k=x_t(B,in_f)，
                    # v=突触输出 syn_in.detach()；共享记忆按批 outer(err,k) 聚合。
                    # out-of-place 重赋值 + no_grad（P140 安全，不破坏活跃图）。
                    with torch.no_grad():
                        pred = torch.einsum("oi,bi->bo", S_local, x_t)      # (B,out_f)
                        err = syn_in.detach() - pred
                        S_local = (S_local * syn.delta_decay
                                   + syn.delta_beta * torch.einsum("bo,bi->oi", err, x_t))
                # [TFT-01] 读出 detach：状态记忆以常量接入，梯度只经 W_eff 路径
                mem_out = torch.einsum("oi,bi->bo", S_local, x_t).detach()
                syn_in = syn_in + mem_out
            # 3) 膜电位积分 + 替代梯度脉冲 + soft reset
            V = (1.0 - layer.dt / tau) * V + layer.dt * syn_in
            spike = layer._spike_apply(V, threshold=layer.threshold, beta=layer.beta)
            v_new = V - spike * layer.threshold
            step_vs.append(v_new)
            V = v_new.detach()
        # [P987 步骤2] 状态真实写回注册 buffer（重新赋值，P140 reset 同款安全模式）
        if do_delta_write:
            syn.S_mem = S_local.detach()
        return torch.stack(step_vs, dim=1).mean(dim=1)   # (B, out_f)


__all__ = ["LiquidSynapse", "LiquidSynapseLayer", "LiquidSynapseTemporalIntegrator"]
