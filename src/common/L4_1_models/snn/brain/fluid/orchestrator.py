# -*- coding: utf-8 -*-
"""
脑液架构编排器 — 认知矩阵·频率↔SNN编码↔液态神经网络↔SNN解码↔认知更新

四层串联 (参考大脑皮层微电路):
  CognitiveUpper       — 认知意识矩阵上层 → 频率波动谱 F(t)
      │  extract_frequency_features()
      ▼
  SNNEncoder           — 速率编码: F(t) → 输入电流 I(t) → LIF脉冲序列
      │  LIFNeuronArray forward()
      ▼
  LiquidBridge         — "脑液"介质: 脉冲→LateralConnection→MembranePotential→STDP
      │  LiquidCognitiveBridge.tick()
      ▼
  SNNDecoder           — 脉冲解码: 液态状态 → 发放率 → 特征向量 → 认知更新
      │  LIFNeuronArray forward() + firing_rate
      ▼
  CognitiveLower       — 认知意识矩阵下层 ← 更新能量/注意力/状态

关键特性:
  - 替代梯度(surrogate gradient): 用 sigmoid 近似脉冲阶跃的梯度
  - STDP+自稳态: 每步 lateral 权重根据前后脉冲痕迹更新
  - 稀疏计算: 脉冲事件驱动，仅活跃神经元消耗计算
  - 频率→电流转换: F(t) 直接作为 SNN 的输入电流(速率编码)
  - 发放率→认知更新: 解码SNN的发放率作为认知矩阵的状态调整量

用法:
  from common.L4_1_models.snn.brain_fluid_orchestrator import BrainFluidOrchestrator

  bfo = BrainFluidOrchestrator(entity_dim=64, state_dim=128)
  bfo.bind_cognitive_matrix(upstream_matrix, downstream_matrix)

  for freq_spectrum in frequency_stream:
      result = bfo.tick(freq_spectrum)
      # result["spike_count"] → 脉冲总数
      # result["liquid_v_mean"] → 液态平均膜电位
      # result["cognitive_delta"] → 认知矩阵更新量
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
import time
import logging
from common.L1_0_definitions.brand import get_logger
from collections import deque
from typing import Dict, Optional, Any, List, Tuple

from common.L4_1_models.snn.brain.fluid._types import BrainFluidTick, DualPulseTick
from common.L4_1_models.snn.brain.fluid.orchestrator_train_mixin import (
    BrainFluidTrainMixin,
)
from common.L4_1_models.snn.brain.fluid.snn_modules import (
    SNNEncoder,
    SNNDecoder,
)

import numpy as np
import torch
import torch.nn as nn

from common.L4_1_models.snn.lif_neuron import LIFNeuronArray
from common.L4_1_models.liquid import (
    LiquidCognitiveBridge,
    DEFAULT_ENTITY_DIM,
    DEFAULT_STATE_DIM,
    DEFAULT_RELATION_DIM,
)
from common.L4_1_models.snn.brain.glia import Astrocyte, Microglia, Oligodendrocyte

# [2026-08-01 P0-3] 替代梯度 — 优雅降级导入
try:
    from common.L4_1_models.snn.surrogate_gradient import (
        surrogate_spike_apply as _ssa,
    )

    _SURROGATE_OK = True
except Exception as _sg_err:
    _ssa = None  # type: ignore
    _SURROGATE_OK = False
    logging.getLogger("BrainFluidOrchestrator").warning(
        "[P0-3] surrogate_gradient 不可用（%s），SNN 编解码仅支持 no_grad 推理路径。",
        _sg_err,
    )


logger = logging.getLogger("BrainFluidOrchestrator")


# ═══════════════════════════════════════════════════════════
# 1. FrequencyToCurrentEncoder — 频率波动 → 输入电流
# ═══════════════════════════════════════════════════════════


class FrequencyToCurrentEncoder(BaseModule):
    """
    频率→电流编码: 将认知矩阵的频率波动谱转换为 SNN 输入电流

    编码策略(速率编码):
      I_i(t) = gain * F_i(t) + baseline
      where F_i(t) ∈ frequency spectrum vector

    如果频率谱维度 < entity_dim，做线性插值填充
    如果频率谱维度 > entity_dim，取前N维
    """

    def __init__(
        self,
        entity_dim: int = DEFAULT_ENTITY_DIM,
        gain: float = 2.0,
        baseline: float = 0.1,
    ):
        self.entity_dim = entity_dim
        self.gain = gain
        self.baseline = baseline

    def encode(self, freq_spectrum: np.ndarray) -> np.ndarray:
        freq = np.asarray(freq_spectrum, dtype=np.float32).ravel()
        n = len(freq)

        if n >= self.entity_dim:
            current = freq[: self.entity_dim]
        else:
            current = np.zeros(self.entity_dim, dtype=np.float32)
            current[:n] = freq
            if n > 1:
                for i in range(n, self.entity_dim):
                    t = (i - n + 1) / (self.entity_dim - n + 1)
                    current[i] = freq[-1] * (1 - t)

        current = self.gain * current + self.baseline
        return np.clip(current, 0.0, 5.0)

    def encode_from_dict(self, freq_dict: Dict[str, Any]) -> np.ndarray:
        arr = np.zeros(16, dtype=np.float32)
        arr[0] = freq_dict.get("dominant_frequency", 0.0)
        arr[1] = freq_dict.get("dominant_magnitude", 0.0)
        energy = freq_dict.get("energy_distribution", [])
        if len(energy) > 0:
            arr[2 : 2 + min(len(energy), 8)] = energy[:8]
        magnitudes = freq_dict.get("magnitudes", [])
        if len(magnitudes) > 0:
            arr[10 : 10 + min(len(magnitudes), 6)] = magnitudes[:6]
        return self.encode(arr)


# ═══════════════════════════════════════════════════════════
# 2. SNNEncoder — 速率编码 → LIF脉冲序列
# ═══════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════
# 4. BrainFluidOrchestrator — 四层串联主控
# ═══════════════════════════════════════════════════════════


class BrainFluidOrchestrator(BrainFluidTrainMixin, nn.Module, BaseModule):
    """(P37 审计：项目共61个Orchestrator类。BrainFluidOrchestrator是脑液编排器，负责认知频率谱↔SNN编码↔液态计算↔SNN解码↔认知的完整tick流程。)

    脑液编排器 — 认知·频率 ↔ SNN编码 ↔ 液态 ↔ SNN解码 ↔ 认知

    完整 tick 流程 (每时间步):
      ┌────────────────────────────────────────────────────┐
      │ CognitiveUpper ──频率谱──► FrequencyToCurrentEncoder│
      │                                     │               │
      │                                     ▼               │
      │              SNNEncoder ──脉冲──► LiquidBridge      │
      │                                     │               │
      │                                     ▼               │
      │              SNNDecoder ──发放率──► CognitiveLower  │
      └────────────────────────────────────────────────────┘

    特性:
      - 每步 STDP (LiquidBridge 内置)
      - 每50步自稳态
      - 每步认知矩阵回写 (通过 push_matrix_update)
    """

    _tiandao_meta = {
        "name": "brain_fluid_orchestrator",
        "brain_region": "brain_fluid",
        "brain_function": "脑脊液介质 — SNN脉冲编码 + 液态神经网络 + 神经递质传递",
        "capabilities": [
            "snn_encoding",
            "liquid_computing",
            "neurotransmitter_relay",
            "stdp_plasticity",
            "homeostasis",
        ],
        "call_site": "cognitive_post",
        "call_method": "tick",
        "call_interval": 1,
        "priority": 40,
        "pyramid_direction": "down",
        "target_system": "consciousness_system",
        "trainable": True,
        "train_method": "",
        "train_interval": 5,
        "auto_wire": [
            "bind_upper_matrix:cognitive_system",
            "bind_lower_matrix:cognitive_system",
        ],
    }

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                "name": "input_projection",
                "type": "Linear",
                "args": {
                    "in_features": "${input_dim}",
                    "out_features": "${hidden_dim}",
                },
            },
            {"name": "activation", "type": "GELU", "args": {}},
            {
                "name": "output_projection",
                "type": "Linear",
                "args": {
                    "in_features": "${hidden_dim}",
                    "out_features": "${output_dim}",
                },
            },
        ]

    def __init__(
        self,
        entity_dim: int = DEFAULT_ENTITY_DIM,
        state_dim: int = DEFAULT_STATE_DIM,
        relation_dim: int = DEFAULT_RELATION_DIM,
        encoder_time_steps: int = 16,
        decoder_time_steps: int = 12,
        freq_gain: float = 1.0,
        layer_config: Optional[List[Dict[str, Any]]] = None,
    ):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name="BrainFluidOrchestrator")

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = entity_dim
        hidden_dim = entity_dim * 2
        output_dim = entity_dim
        context = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.entity_dim = entity_dim
        self.state_dim = state_dim
        self.relation_dim = relation_dim

        self.freq_encoder = FrequencyToCurrentEncoder(entity_dim, gain=freq_gain)
        self.snn_encoder = SNNEncoder(
            num_neurons=entity_dim,
            time_steps=encoder_time_steps,
            tau=2.0,
            threshold=0.35,
        )
        self.liquid_bridge = LiquidCognitiveBridge(
            entity_dim=entity_dim,
            state_dim=state_dim,
            relation_dim=relation_dim,
        )
        self.snn_decoder = SNNDecoder(
            num_neurons=entity_dim,
            time_steps=decoder_time_steps,
            threshold=0.45,
        )

        # [Phase 6.5 P0-3] 接通 TouchSpikeTrain — 消除孤儿组件
        # 触觉脉冲编码器：touch 输入 → 脉冲序列 → 叠加到频率谱（动态激活 + 优雅降级）
        self.touch_spike_train = None
        try:
            from common.L4_1_models.sensory.spike_encoding import TouchSpikeTrain

            self.touch_spike_train = TouchSpikeTrain(
                dim=entity_dim,
                steps=8,
                threshold=1.2,
                decay=0.8,
            )
            logger.info(
                "[P0-3] TouchSpikeTrain 已接通 BrainFluidOrchestrator（dim=%d）",
                entity_dim,
            )
        except Exception as _e:
            logger.warning(
                "[P0-3] TouchSpikeTrain 接通失败（%s），touch 通道降级为直通", _e
            )

        # ── 星形胶质细胞 (Phase 1): 代谢调节 + 离子稳态 + 突触支持 ──
        self.astrocyte = Astrocyte(num_units=entity_dim)

        # ── 小胶质细胞 (Phase 2): 免疫监视 + 突触修剪 + 睡眠清理 ──
        self.microglia = Microglia(num_units=entity_dim)

        # ── 少突胶质细胞 (Phase 3): 髓鞘形成 + 跳跃传导 ──
        self.oligodendrocyte = Oligodendrocyte(num_units=entity_dim)

        self._tick_count: int = 0
        self._history: deque = deque(maxlen=500)
        self._bound_upper: Any = None
        self._bound_lower: Any = None
        self._surrogate_beta: float = 10.0

    def bind_upper_matrix(self, matrix: Any):
        self._bound_upper = matrix
        self.liquid_bridge.bind_cognitive_matrix(matrix)

    def bind_lower_matrix(self, matrix: Any):
        self._bound_lower = matrix

    def bind_concept_storage(self, storage: Any):
        self.liquid_bridge.bind_concept_storage(storage)

    def register_concept(self, entity_idx: int, concept_name: str):
        self.liquid_bridge.register_concept_entity(entity_idx, concept_name)

    # ── 统一训练接口（TrainableComponent，P373） ──
    # 实现见 orchestrator_train_mixin.py（BrainFluidTrainMixin：get_component_name +
    # train_step 挂 forward，loss 三项全有 grad_fn，防 P883 世代假进步）

    # ── 主 tick ──

    def forward(self, freq_input, touch_input=None):
        """[P1-1 2026-08-01 重写] 训练通道 — 四层串联脉冲路径，全 torch autograd 图连续。

        [Phase 6.5 P0-3] 新增 touch_input 可选参数：触觉输入经 TouchSpikeTrain 编码后叠加到频率谱。

        梯度贯穿链路（硬约束 L12）：
          freq_input (B,F) → freq_encoder(detach 纯数值) → I(B,N)
            → snn_encoder.forward(I)  [SurrogateSpikeFn 注入点 ②]
            → pulse_sum(B,N)          [detach 后注入 liquid_bridge：局部 STDP 不进全局 autograd]
            → liquid_bridge.tick(numpy)  → liquid_vec(B,N)  [回到 torch 张量]
            → snn_decoder.forward(liquid_vec)  [SurrogateSpikeFn 注入点 ③]
            → action/cog_delta(B,N)

        Args:
            freq_input:  (B, F) torch.Tensor / numpy / list  频率谱向量（batch 可选）
            touch_input: (B, F_touch) 可选，触觉特征向量；None 时跳过触觉通道
        Returns:
            encoder_spikes:   (B, N, T_enc)  torch.Tensor  SNN 编码脉冲序列（可反传）
            encoder_membrane: (B, N, T_enc)  torch.Tensor  各步膜电位
            encoder_spike_sum:(B, N)         torch.Tensor  时间维发放总数
            decoder_spikes:   (B, N, T_dec)  torch.Tensor  SNN 解码脉冲序列（可反传）
            decoder_fr:       (B, N)         torch.Tensor  解码器发放率
            cog_delta:        (B, N)         torch.Tensor  认知更新量（可反传，SNNDecoder.out_proj 之后的输出）
            liquid_v_mean:    (B,)           torch.Tensor  液态膜电位均值
            lateral_mean:     (B,)           torch.Tensor  液态侧向连接均值
        """
        # ── Step 1: 输入准备（torch + batch）──
        if not isinstance(freq_input, torch.Tensor):
            freq_input = torch.tensor(
                np.asarray(freq_input, dtype=np.float32), dtype=torch.float32
            )
        fi = freq_input.to(dtype=torch.float32)
        if fi.dim() == 1:
            fi = fi.unsqueeze(0)
        B = fi.shape[0]

        # ── [Phase 6.5 P0-3] 触觉脉冲编码 + 频率谱融合 ──
        # touch_input → TouchSpikeTrain → 脉冲发放率 → 叠加到频率谱（动态激活 + 优雅降级）
        if touch_input is not None and self.touch_spike_train is not None:
            if not isinstance(touch_input, torch.Tensor):
                touch_input = torch.tensor(
                    np.asarray(touch_input, dtype=np.float32), dtype=torch.float32
                )
            ti = touch_input.to(dtype=fi.dtype, device=fi.device)
            if ti.dim() == 1:
                ti = ti.unsqueeze(0)
            # 对齐 batch size
            if ti.shape[0] != B:
                ti = ti.expand(B, -1)
            # 对齐 dim：pad/trunc 到 entity_dim
            touch_dim = ti.shape[1]
            if touch_dim < self.entity_dim:
                pad = torch.zeros(
                    B, self.entity_dim - touch_dim, dtype=ti.dtype, device=ti.device
                )
                ti = torch.cat([ti, pad], dim=1)
            elif touch_dim > self.entity_dim:
                ti = ti[:, : self.entity_dim]
            # TouchSpikeTrain.forward: (B, dim) → (spikes (B, steps, dim), mem (B, dim))
            try:
                touch_result = self.touch_spike_train(ti)
                # 解包 tuple（spikes, mem）
                if isinstance(touch_result, (tuple, list)):
                    touch_spikes = touch_result[0]  # (B, steps, dim)
                else:
                    touch_spikes = touch_result
                # 发放率 = 时间维平均 (B, steps, dim) → (B, dim)
                if touch_spikes.dim() == 3:
                    # steps 在 dim=1，对 dim=1 取平均
                    touch_fr = touch_spikes.mean(dim=1)  # (B, dim)
                else:
                    touch_fr = touch_spikes
                # 叠加到频率谱（触觉增强感知输入，权重 0.3）
                if touch_fr.shape[1] >= fi.shape[1]:
                    fi = fi + 0.3 * touch_fr[:, : fi.shape[1]]
                else:
                    pad_amt = fi.shape[1] - touch_fr.shape[1]
                    touch_fr_padded = torch.nn.functional.pad(touch_fr, (0, pad_amt))
                    fi = fi + 0.3 * touch_fr_padded
            except Exception as _e:
                logger.warning(
                    "[P0-3] TouchSpikeTrain forward 失败（%s），跳过触觉融合", _e
                )

        # ── Step 2: 频率 → 输入电流（纯 torch，保证 autograd 连通 freq→I→... 全链路）
        #    数学等价于 self.freq_encoder.encode（速率编码）：
        #      if n >= N: current = freq[:N]  →  I = gain * F_pad + baseline
        #      if n <  N: F_pad[:n] = freq[:n]; F_pad[n:] 线性外推 freq[-1]*(1-t)
        #    使用纯 torch 运算替代 numpy 中转，保证 dI/dfreq 存在（非零）
        entity_dim = self.entity_dim
        gain = float(self.freq_encoder.gain)
        baseline = float(self.freq_encoder.baseline)
        F_in = fi  # (B, n)
        n = F_in.shape[1]
        if n >= entity_dim:
            F_pad = F_in[:, :entity_dim]  # (B, N)  trunc
        else:
            pad = torch.zeros(B, entity_dim, dtype=F_in.dtype, device=F_in.device)
            pad[:, :n] = F_in[:, :n]
            if n == 0:
                F_pad = pad
            elif n == 1:
                # 只有1个频率：重复填充（保持数值等价原 numpy 分支）
                pad[:, n:] = F_in[:, -1:].repeat(1, entity_dim - n)
                F_pad = pad
            else:
                # 线性外推：freq[-1] * (1 - t)，t=(i-n+1)/(entity_dim - n + 1)
                # 构造 t ∈ (0,1]  for i ∈ [n, entity_dim-1]
                idx = torch.arange(
                    entity_dim - n, dtype=F_in.dtype, device=F_in.device
                )  # 0..(entity_dim-n-1)
                denom = float(entity_dim - n + 1)
                t = (idx + 1.0) / denom  # (L,)
                extrap = F_in[:, -1:] * (1.0 - t.unsqueeze(0))  # (B, L)
                pad[:, n:] = extrap
                F_pad = pad
        I = gain * F_pad + baseline  # (B, entity_dim)  可反传

        # ── Step 3: SNN 编码（替代梯度 ②，可反传）
        enc_spikes, enc_membrane = self.snn_encoder(I)  # (B,N,T_enc), (B,N,T_enc)
        enc_sum = enc_spikes.sum(dim=-1)  # (B,N)  时间维发放数

        # ── Step 4: 液态桥（局部 STDP，不走全局 autograd → detach + numpy）
        bridge_in_np = (enc_sum.detach().cpu().numpy() * 0.15).astype(
            np.float32
        )  # (B,N)
        liquid_v_list = []
        lateral_list = []
        V_mean_list = []
        for b in range(B):
            liq_res = self.liquid_bridge.tick(external_input=bridge_in_np[b])
            V_vec_b = np.asarray(self.liquid_bridge.membrane.V, dtype=np.float32)
            if V_vec_b.ndim > 1:
                v_b = np.mean(V_vec_b, axis=1).ravel()
            else:
                v_b = V_vec_b.ravel()
            if v_b.size < self.entity_dim:
                pad = np.zeros(self.entity_dim, dtype=np.float32)
                pad[: v_b.size] = v_b
                v_b = pad
            else:
                v_b = v_b[: self.entity_dim]
            liquid_v_list.append(v_b)
            lateral_list.append(float(liq_res.get("lateral_mean", 0.0)))
            V_mean_list.append(
                float(
                    self.liquid_bridge.get_liquid_state()
                    .get("membrane", {})
                    .get("V_mean", 0.0)
                )
            )
        liquid_vec = torch.as_tensor(
            np.stack(liquid_v_list, axis=0), dtype=fi.dtype, device=fi.device
        )  # (B,N)
        lateral_batch = torch.as_tensor(
            np.array(lateral_list, dtype=np.float32), dtype=fi.dtype, device=fi.device
        )
        V_mean_batch = torch.as_tensor(
            np.array(V_mean_list, dtype=np.float32), dtype=fi.dtype, device=fi.device
        )

        # ── Step 5: SNN 解码（替代梯度 ③，可反传）
        dec_spikes, dec_fr, cog_delta = self.snn_decoder(
            liquid_vec
        )  # (B,N,T_dec), (B,N), (B,N)

        return (
            enc_spikes,
            enc_membrane,
            enc_sum,
            dec_spikes,
            dec_fr,
            cog_delta,
            V_mean_batch,
            lateral_batch,
        )

    def tick(
        self,
        freq_input: Optional[np.ndarray] = None,
        freq_dict: Optional[Dict[str, Any]] = None,
        touch_input: Optional[np.ndarray] = None,
    ) -> BrainFluidTick:
        self._tick_count += 1
        t0 = time.perf_counter()

        if freq_input is not None:
            freq_vec = np.asarray(freq_input, dtype=np.float32).ravel()
            # 时域噪声注入 — 模拟真实频率波动, 防止静态拓扑
            noise = np.random.normal(0, 0.04, size=len(freq_vec)).astype(np.float32)
            freq_vec = freq_vec + noise
        elif freq_dict is not None:
            freq_vec = self.freq_encoder.encode_from_dict(freq_dict)
        else:
            freq_vec = self._extract_matrix_frequency()

        # ── [P1-1] tick 复用 forward：with torch.no_grad() → 再取 numpy
        # [Phase 6.5 P0-3] 传入 touch_input（可选）
        with torch.no_grad():
            (
                enc_spikes_t,
                enc_membrane_t,
                enc_sum_t,
                dec_spikes_t,
                dec_fr_t,
                cog_delta_t,
                V_mean_t,
                lateral_t,
            ) = self.forward(freq_vec.reshape(1, -1), touch_input=touch_input)
        # 结果 → numpy（tick 返回 numpy 字段，保持向后兼容）
        encoder_spikes = (
            enc_spikes_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        )
        encoder_membrane = (
            enc_membrane_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        )
        encoder_spike_sum = (
            enc_sum_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        )
        decoder_spikes = (
            dec_spikes_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        )
        firing_rate = dec_fr_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        cog_delta = cog_delta_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        lateral_mean = float(lateral_t.squeeze(0).item())
        V_mean = float(V_mean_t.squeeze(0).item())
        liquid_full = self.liquid_bridge.get_liquid_state()
        if "membrane" in liquid_full and "V_mean" not in liquid_full["membrane"]:
            liquid_full["membrane"]["V_mean"] = V_mean
        if "lateral_mean" not in liquid_full:
            liquid_full["lateral_mean"] = lateral_mean

        # ── [Astrocyte 离子稳态 / 代谢 / 突触支持] 第一步：阈值调制（仅影响后续 tick 电流，当前 tick 已走 forward）
        thresh_mod = self.astrocyte.get_threshold_modulation()
        if thresh_mod is None or not (
            hasattr(thresh_mod, "shape") and thresh_mod.shape == cog_delta.shape
        ):
            thresh_mod = None

        # 构造突触使用记录 (encoder → liquid 方向的高频连接)
        synapses_for_astro: list = []
        if encoder_spike_sum.size >= 4:
            top_k = min(6, encoder_spike_sum.size // 4)
            top_indices = np.argsort(-encoder_spike_sum)[:top_k]
            for i in top_indices:
                cnt = int(max(1, encoder_spike_sum[i]))
                synapses_for_astro.append((int(i), int(i), cnt))

        # [Astrocyte 代谢调节] 活动度向量 = encoder脉冲 + decoder发放率 的联合活动
        combined_activity = encoder_spike_sum + firing_rate * 30.0

        # [Astrocyte 主 tick] 三功能串联: 离子/代谢/突触 + 钙波
        astro_stats = self.astrocyte.tick_with_inputs(
            activity_vector=combined_activity,
            unit_activity=combined_activity,
            synapses=synapses_for_astro,
            do_calcium_wave=True,
        )

        # [Microglia 免疫监视 + 突触修剪] (Phase 2)
        microglia_stats = self.microglia.tick_with_inputs(
            firing_rates=firing_rate,
            astrocyte=self.astrocyte,
            force_sleep=False,
        )

        # [Oligodendrocyte 髓鞘形成 + 跳跃传导] (Phase 3)
        oligodendrocyte_stats = self.oligodendrocyte.tick_with_inputs(
            astrocyte=self.astrocyte,
        )

        # [Astrocyte 代谢调节结果] 能量配额加权: 高配额区域 → cog_delta 增益
        energy_alloc = astro_stats.get("energy_allocation", {})
        if energy_alloc:
            region_keys = list(energy_alloc.keys())
            if len(region_keys) >= 1:
                avg_alloc = sum(energy_alloc.values()) / max(1, len(region_keys))
                alloc_gain = min(
                    1.25,
                    max(
                        0.85,
                        avg_alloc
                        / (
                            self.astrocyte.total_energy_budget
                            / max(1, len(region_keys))
                        ),
                    ),
                )
                cog_delta = cog_delta * alloc_gain

        if self._bound_lower is not None:
            try:
                if hasattr(self._bound_lower, "matrix"):
                    current_t = min(
                        getattr(self._bound_lower, "time_idx", 0),
                        self._bound_lower.time_steps - 1,
                    )
                    for i in range(min(self.entity_dim, len(cog_delta))):
                        self._bound_lower.matrix[
                            current_t, i, :, : min(self.state_dim, 4)
                        ] += cog_delta[i] * 0.05
            except Exception as e:
                logger.debug("tick 执行失败: %s", e)
                import traceback

                get_logger("brain_fluid_orchestrator").debug(
                    "skip: %s", traceback.format_exc()[-120:]
                )
        total_energy = float(np.sum(encoder_spike_sum) + V_mean * self.entity_dim)

        tick_result = BrainFluidTick(
            tick_id=self._tick_count,
            timestamp=time.time(),
            freq_input=freq_vec,
            encoder_spikes=encoder_spikes,
            encoder_membrane=encoder_membrane,
            liquid_state=liquid_full,
            decoder_spikes=decoder_spikes,
            decoder_firing_rate=firing_rate,
            cognitive_delta=cog_delta,
            lateral_mean=lateral_mean,
            total_energy=total_energy,
            spike_count_total=int(np.sum(encoder_spike_sum) + np.sum(decoder_spikes)),
            active_entities=int(np.sum(firing_rate > 0.05)),
            metadata={
                "elapsed_ms": (time.perf_counter() - t0) * 1000,
                "encoder_spike_count": int(np.sum(encoder_spike_sum)),
                "decoder_spike_count": int(np.sum(decoder_spikes)),
                # ── Astrocyte (Phase 1) 三功能统计 ──
                "astrocyte": {
                    "state": astro_stats.get("state", "resting"),
                    "mean_calcium": astro_stats.get("mean_calcium", 0.0),
                    "active_units": astro_stats.get("active_units", 0),
                    "ionic": astro_stats.get("ionic", {}),
                    "energy_regions": energy_alloc,
                    "synapses": astro_stats.get("synapses", {}),
                    "calcium_wave": astro_stats.get("calcium_wave", {}),
                },
                # ── Microglia (Phase 2) 免疫/修剪统计 ──
                "microglia": {
                    "state": microglia_stats.get("state", "resting"),
                    "anomaly_count": microglia_stats.get("anomaly", {}).get("count", 0),
                    "pruned": microglia_stats.get("prune", {}).get("pruned", 0),
                    "total_pruned": microglia_stats.get("total_pruned", 0),
                },
                # ── Oligodendrocyte (Phase 3) 髓鞘/传导统计 ──
                "oligodendrocyte": {
                    "state": oligodendrocyte_stats.get("state", "resting"),
                    "myelin_paths": oligodendrocyte_stats.get("myelin", {}).get(
                        "myelinated_paths", 0
                    ),
                    "myelin_coverage": oligodendrocyte_stats.get("myelin", {}).get(
                        "coverage_mean", 0.0
                    ),
                    "skipable_paths": oligodendrocyte_stats.get("conduction", {}).get(
                        "skipable_paths", 0
                    ),
                },
            },
        )

        self._history.append(tick_result)
        return tick_result

    def _extract_matrix_frequency(self) -> np.ndarray:
        signal = self.liquid_bridge.extract_matrix_signal()
        d = len(signal)
        freq_vec = np.zeros(max(16, d), dtype=np.float32)
        freq_vec[:d] = signal[:d]
        if d >= 4:
            freq_vec[0] = np.mean(np.abs(signal))
            freq_vec[1] = np.std(signal)
            freq_vec[2] = float(np.max(signal) - np.min(signal))
            freq_vec[3] = float(np.median(np.abs(signal)))
        return freq_vec

    # ── 批量处理 ──

    def process_sequence(
        self,
        freq_sequence: List[np.ndarray],
        stride: int = 1,
    ) -> List[BrainFluidTick]:
        return [
            self.tick(freq_input=freq_sequence[t])
            for t in range(0, len(freq_sequence), stride)
        ]

    def process_frequency_dicts(
        self,
        freq_dicts: List[Dict[str, Any]],
    ) -> List[BrainFluidTick]:
        return [self.tick(freq_dict=fd) for fd in freq_dicts]

    # ── 查询 ──

    def get_liquid_state(self) -> Dict[str, Any]:
        return self.liquid_bridge.get_liquid_state()

    def get_connection_stats(self) -> Dict[str, Any]:
        return self.liquid_bridge.lateral.get_adjacency_stats()

    def get_firing_rates(self, window: int = 100) -> np.ndarray:
        return self.liquid_bridge.membrane.get_firing_rates(window)

    def get_surrogate_gradient(self, membrane_potential: np.ndarray) -> np.ndarray:
        return 1.0 / (
            1.0
            + np.exp(
                -self._surrogate_beta
                * (membrane_potential - self.liquid_bridge.membrane.threshold)
            )
        )

    def reset(self):
        self._tick_count = 0
        self._history.clear()
        self.snn_encoder.reset()
        self.snn_decoder.reset()
        self.liquid_bridge.reset()

    # ── 统计 ──

    def get_statistics(self) -> Dict[str, Any]:
        if not self._history:
            return {"tick_count": 0}

        recent = list(self._history)[-100:]
        return {
            "tick_count": self._tick_count,
            "entity_dim": self.entity_dim,
            "state_dim": self.state_dim,
            "recent_avg_spike_count": float(
                np.mean([t.spike_count_total for t in recent])
            ),
            "recent_avg_energy": float(np.mean([t.total_energy for t in recent])),
            "recent_avg_lateral": float(np.mean([t.lateral_mean for t in recent])),
            "recent_active_rate": float(
                np.mean([t.active_entities / max(self.entity_dim, 1) for t in recent])
            ),
            "liquid": self.liquid_bridge.get_liquid_state(),
            "connections": self.liquid_bridge.lateral.get_adjacency_stats(),
        }

    def get_history(self, last_n: int = 50) -> List[Dict[str, Any]]:
        history = list(self._history)
        return [t.to_dict() for t in history[-last_n:]]

    # ── [P1-1] 兼容层：保留旧线性层 forward 的别名（_built_layers 仍可能被上层直接调用）──
    def linear_projection_forward(self, x: torch.Tensor) -> torch.Tensor:
        """兼容原 _built_layers（3层MLP）的前向，不参与脉冲链路。
        上层若需要通用 MLP 投影，显式调用本方法；本类的 forward() 已统一为脉冲链路。
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x


# ═══════════════════════════════════════════════════════════
# 5. 一键入口
# ═══════════════════════════════════════════════════════════


def create_brain_fluid(
    entity_dim: int = DEFAULT_ENTITY_DIM,
    state_dim: int = DEFAULT_STATE_DIM,
    bind_upper: Any = None,
    bind_lower: Any = None,
) -> BrainFluidOrchestrator:
    bfo = BrainFluidOrchestrator(
        entity_dim=entity_dim,
        state_dim=state_dim,
    )
    if bind_upper is not None:
        bfo.bind_upper_matrix(bind_upper)
    if bind_lower is not None:
        bfo.bind_lower_matrix(bind_lower)
    return bfo


def demo_brain_fluid_loop(
    steps: int = 100,
    entity_dim: int = 64,
    state_dim: int = 128,
) -> List[Dict[str, Any]]:
    bfo = BrainFluidOrchestrator(entity_dim=entity_dim, state_dim=state_dim)

    results = []
    for step in range(steps):
        freq = np.sin(np.linspace(0, 2 * np.pi, entity_dim) + step * 0.1) * 0.5 + 0.5
        tick = bfo.tick(freq_input=freq)
        results.append(tick.to_dict())

    return results


# ═══════════════════════════════════════════════════════════
# 6. SNNInputEncoder — 原始感知→种群编码→脉冲注入上层认知
# ═══════════════════════════════════════════════════════════

# DEPRECATED: SNNInputEncoder 与 SNNEncoder（本文件上方 #2 节）功能重复，均为 SNN 编码器。
# 优化决策：SNN 接线图优化（编码器/解码器双份 — SNNEncoder/SNNInputEncoder 完全重复）
# 新代码请使用本文件的 SNNEncoder（速率编码，更通用）。
# 计划删除时间：v5.0.0 之后评估移除
#
# [P0-3c 2026-08-01 改造]  废弃类依然修复：去 no_grad、加 nn.Module 继承 + forward()，
# 保证仍在调用此废弃类的旧代码的梯度流不被切断（硬约束 L12：所有子模块必须参与端到端训练）。
# [P168] 双脉冲架构类已提取到 orchestrator_dual_pulse.py，re-import 保持向后兼容
from common.L4_1_models.snn.brain.fluid.orchestrator_dual_pulse import (  # noqa: F401
    SNNInputEncoder,
    SNNOutputDecoder,
    PulseFeedbackLoop,
    DualPulseCognitiveArchitecture,
    create_dual_pulse_architecture,
    demo_dual_pulse_loop,
)

__all__ = [
    "BrainFluidTick",
    "BrainFluidOrchestrator",
    "FrequencyToCurrentEncoder",
    "SNNEncoder",
    "SNNDecoder",
    "create_brain_fluid",
    "demo_brain_fluid_loop",
]
