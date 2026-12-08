# -*- coding: utf-8 -*-
"""液态桥接层 — 通过液态神经元连接多个独立神经网络

核心思想:
  传统多层网络:  A → B → C (固定串行)

  液态桥接:
        ┌─── vision NN ───┐
        │                  │
        ├── language NN ──┤
        │                  ├── LiquidNeuronPopulation ──→ 认知矩阵
        ├── reasoning NN ─┤
        │                  │
        └─── motor NN ────┘

  液态桥的特性:
    1. 每个上游网络 → LTC 神经元子群 (不同 τ)
    2. 液态群体内横向连接: STDP 动态拓扑 (生灭)
    3. 液态群体 → 下游统一输出 → 认知矩阵

  类比大脑:
    皮层区域(V1/V2/MT/IT) → 前额叶(PFC) → 工作记忆
    液态桥就是 PFC 的等价物 — 多输入整合 + 注意力分配
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.liquid.bridge_types import (
    BridgeChannel,
    BridgeTick,
)

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# [P371 2026-09-30] 状态：deprecated（numpy 研究原型，保留用于回退/参考）
# 液态突触可训练推理请走 torch 版：LiquidNeuronPopulationTorch（neuron.py，P213-SIOF 可增长）
# [P444] 研究原型：numpy STDP 拓扑重连（DynamicTopology 横向连接生灭），未接入训练/autograd；
#        本文件路径含 research/，仅作机制验证与回退参考。
import numpy as np

from .neuron import (LiquidTimeConstantNeuronNeuronL4 as LiquidTimeConstantNeuron,
                     LiquidNeuronPopulationNeuronL4 as LiquidNeuronPopulation)
from .topology import DynamicTopology

logger = logging.getLogger("LiquidBridge")


class LiquidNeuralBridge(BaseModule):
    """液态神经桥接器

    将 N 个独立的神经网络通过液态神经元群连接在一起。

    用法:
      bridge = LiquidNeuralBridge(n_neurons=256)

      # 注册上游网络
      bridge.register("vision",     128, tau_base=8.0,  priority=1.2)
      bridge.register("language",   64,  tau_base=15.0, priority=1.0)
      bridge.register("reasoning",  32,  tau_base=25.0, priority=0.8)
      bridge.register("motor",      32,  tau_base=5.0,  priority=1.5)

      # 每个 tick: 各网络输出 → 液态整合 → 统一输出
      for sensory_frame in stream:
          signals = {
              "vision":    vision_net.forward(frame),
              "language":  lang_net.forward(frame),
              "reasoning": reason_net.forward(frame),
              "motor":     motor_net.forward(frame),
          }
          tick = bridge.tick(signals)
          # tick.output_vector → 下游 (认知矩阵 / 决策器)
    """

    def __init__(self, n_neurons: int = 256,
                  max_connections: int = 2048,
                  dt: float = 0.1):
        self.n_neurons = n_neurons
        self.dt = dt

        self._channels: Dict[str, BridgeChannel] = {}
        self._liquid = LiquidNeuronPopulation(
            n_neurons, n_input=n_neurons, tau_base=15.0)
        self._topology = DynamicTopology(
            n_neurons, max_connections,
            birth_threshold=0.2, death_threshold=0.002)
        self._channel_neurons: Dict[str, Tuple[int, int]] = {}

        self._tick = 0
        self._output_history = deque(maxlen=100)
        self._merge_quality_history = deque(maxlen=50)

    def register(self, name: str, n_neurons: int,
                  tau_base: float = 15.0,
                  priority: float = 1.0):
        """注册一个上游网络通道

        Args:
            name: 通道名 (vision/language/reasoning/motor)
            n_neurons: 分配给此通道的液态神经元数
            tau_base: LTC 基础时间常数 (小=快响应, 大=慢整合)
            priority: 优先级 (注意力权重)
        """
        if name in self._channels:
            return

        start_idx = sum(c.n_neurons for c in self._channels.values())
        end_idx = start_idx + n_neurons

        self._channels[name] = BridgeChannel(
            name=name, n_neurons=n_neurons,
            tau_base=tau_base, priority=priority,
            ltc=LiquidTimeConstantNeuron(
                n_input=n_neurons, n_hidden=n_neurons,
                tau_base=tau_base, dt=self.dt))
        self._channel_neurons[name] = (start_idx, end_idx)
        logger.info("液态桥注册通道: %s (%d神经元, τ=%.1f)",
                     name, n_neurons, tau_base)

    def tick(self, signals: Dict[str, np.ndarray],
              attention_weights: Dict[str, float] = None
              ) -> BridgeTick:
        """一次液态桥接处理

        Args:
            signals: {channel_name: np.ndarray} 各网络输出
            attention_weights: {channel: weight} 可选注意力分配

        Returns:
            BridgeTick
        """
        self._tick += 1

        channel_outputs: Dict[str, dict] = {}
        all_spikes = np.zeros(self.n_neurons, dtype=np.float32)

        for name, signal in signals.items():
            if name not in self._channels:
                continue

            ch = self._channels[name]
            si, ei = self._channel_neurons[name]
            n = ei - si

            signal_flat = signal.ravel().astype(np.float32)[:ch.n_neurons]
            if len(signal_flat) < ch.n_neurons:
                signal_flat = np.pad(signal_flat,
                                      (0, ch.n_neurons - len(signal_flat)))

            state = ch.ltc.step(signal_flat)
            spike_count = int(np.sum(state.spike > 0))

            all_spikes[si:ei] = state.spike[:n]

            attention = (attention_weights or {}).get(name, ch.priority)
            channel_outputs[name] = {
                "h_mean": float(np.mean(state.h)),
                "spikes": spike_count,
                "tau_mean": float(np.mean(state.tau)),
                "attention": attention,
            }

        # 动态拓扑更新
        self._topology.update(all_spikes, all_spikes)
        births = self._topology.maybe_rewire()
        topo_stats = self._topology.get_topology_stats()

        # 液态群体整合
        pop_result = self._liquid.step(all_spikes)

        # 加权融合输出
        output = np.zeros(self.n_neurons, dtype=np.float32)
        total_weight = 0.0
        for name, info in channel_outputs.items():
            si, ei = self._channel_neurons[name]
            w = info["attention"]
            output[si:ei] += pop_result["membrane"][si:ei] * w
            total_weight += w
        output = output / max(total_weight, 1e-8)

        # 融合质量 = output 向量与各通道的余弦相似度均值
        merge_quality = self._compute_merge_quality(output, signals)

        # 主导通道
        dominant = max(channel_outputs.items(),
                       key=lambda kv: kv[1]["spikes"])[0]

        self._output_history.append(output)

        return BridgeTick(
            tick_id=self._tick,
            channels=channel_outputs,
            topology=topo_stats,
            liquid_active=pop_result["active_count"],
            output_vector=output,
            dominant_channel=dominant,
            merge_quality=round(merge_quality, 4),
        )

    def _compute_merge_quality(self, output: np.ndarray,
                                 signals: Dict[str, np.ndarray]) -> float:
        sims = []
        for name, signal in signals.items():
            if name not in self._channel_neurons:
                continue
            si, ei = self._channel_neurons[name]
            out_slice = output[si:ei]
            sig_flat = signal.ravel().astype(np.float32)[:ei - si]
            if len(sig_flat) < len(out_slice):
                sig_flat = np.pad(sig_flat,
                                   (0, len(out_slice) - len(sig_flat)))
            elif len(sig_flat) > len(out_slice):
                sig_flat = sig_flat[:len(out_slice)]

            dot = np.dot(out_slice, sig_flat)
            norm = (np.linalg.norm(out_slice) * np.linalg.norm(sig_flat) + 1e-8)
            sims.append(float(dot / norm))

        quality = float(np.mean(sims)) if sims else 0.0
        self._merge_quality_history.append(quality)
        return quality

    def get_topology_matrix(self) -> np.ndarray:
        return self._topology.get_adjacency()

    def get_connectivity_heatmap(self) -> dict:
        """获取各通道之间的连接密度"""
        channels = list(self._channel_neurons.keys())
        n = len(channels)
        heatmap = np.zeros((n, n), dtype=np.float32)

        adj = self._topology.get_adjacency()
        for i, chi in enumerate(channels):
            si, ei = self._channel_neurons[chi]
            for j, chj in enumerate(channels):
                sj, ej = self._channel_neurons[chj]
                sub = adj[si:ei, sj:ej]
                heatmap[i, j] = float(np.mean(np.abs(sub)))

        return {
            "channels": channels,
            "matrix": heatmap.tolist(),
        }

    def get_stats(self) -> dict:
        topo = self._topology.get_topology_stats()
        merge = (np.mean(self._merge_quality_history)
                 if self._merge_quality_history else 0.0)
        return {
            "tick": self._tick,
            "channels": len(self._channels),
            "total_neurons": self.n_neurons,
            "connections": topo.n_connections,
            "max_connections": topo.max_connections,
            "density": topo.density,
            "births": topo.births,
            "deaths": topo.deaths,
            "cluster_coefficient": topo.cluster_coefficient,
            "merge_quality": round(merge, 4),
            "output_stability": self._compute_stability(),
        }

    def _compute_stability(self) -> float:
        if len(self._output_history) < 10:
            return 1.0
        vecs = np.array(self._output_history, dtype=np.float32)
        diffs = np.diff(vecs[-10:], axis=0)
        volatility = float(np.mean(np.abs(diffs)))
        stability = 1.0 / (1.0 + volatility)
        return round(stability, 4)

    def reset(self):
        self._tick = 0
        self._topology.reset()
        self._output_history.clear()
        self._merge_quality_history.clear()
        for ch in self._channels.values():
            if ch.ltc:
                ch.ltc.reset()
