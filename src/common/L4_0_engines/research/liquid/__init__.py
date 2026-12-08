# -*- coding: utf-8 -*-
"""液态神经元模块 — LTC自适应时间常数 + STDP动态拓扑 + 多网络桥接

三层架构:
  neuron.py    液态时间常数神经元 (LTC) — 自适应 τ, RK2 ODE求解
  topology.py  动态网络拓扑 — STDP驱动突触生灭 + 小世界图演化
  bridge.py    液态神经桥接器 — 液态神经元连接多个独立神经网络

核心思想:
  传统 MLP:  W 固定,  前向传一次
  液态桥:   τ 自适应, 拓扑动态演化, 多源整合

类比大脑:
  皮层区域 (vision/language/reasoning/motor)
      │ 各自编码
      ▼
  LiquidNeuronPopulation (LTC × 256, 异步 τ)
      │ STDP + 侧抑制 + 赢者通吃
      ▼
  前额叶等价整合 → 统一输出

用法:
  from common.L4_0_engines.research.liquid import (
      LiquidTimeConstantNeuron, LiquidNeuronPopulation,  # 神经元
      DynamicTopology, TopologyStats,                      # 拓扑
      LiquidNeuralBridge, BridgeTick,                      # 桥接
  )

  bridge = LiquidNeuralBridge(n_neurons=256)
  bridge.register("vision",    128, tau_base=8.0)   # 快速视觉
  bridge.register("language",   64, tau_base=15.0)  # 中速语言
  bridge.register("reasoning",  32, tau_base=25.0)  # 慢速推理

  for frame in stream:
      signals = {
          "vision":    vision_output,
          "language":  lang_output,
          "reasoning": reason_output,
      }
      tick = bridge.tick(signals)
      topo = bridge.get_topology_matrix()   # 可视化拓扑演化
"""

from .neuron import (LiquidTimeConstantNeuronNeuronL4 as LiquidTimeConstantNeuron,
                      LiquidNeuronPopulationNeuronL4 as LiquidNeuronPopulation,
                       NeuronState)
from .topology import (DynamicTopology, TopologyStats, Synapse)
from .bridge import (LiquidNeuralBridge, BridgeTick,
                       BridgeChannel)
from .coupling import (LTCCouplingUnit, DynamicCouplingController,
                         CouplingSnapshot)

__all__ = [
    "LiquidTimeConstantNeuron", "LiquidNeuronPopulation", "NeuronState",
    "DynamicTopology", "TopologyStats", "Synapse",
    "LiquidNeuralBridge", "BridgeTick", "BridgeChannel",
    "LTCCouplingUnit", "DynamicCouplingController", "CouplingSnapshot",
]
