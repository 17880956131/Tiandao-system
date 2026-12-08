# -*- coding: utf-8 -*-
"""
whole_brain.quantum — 量子认知计算支撑层（魂层薄壳）

定位（WB-CCM §7）：
  量子认知系统不是独立脑区，是意识区域的量子效应运转引擎。
  WB-CCM定义希尔伯特意识空间（HCS）为"状态载体"（场），
  本模块提供场中量子效应的运转机制：演化、测量、稳定、桥接。

职责分工：
  ┌─────────────────────────────────────────────────────┐
  │  WB-CCM §7 问题          → 本模块的回答              │
  ├─────────────────────────────────────────────────────┤
  │  谁执行态矢演化？         → QuantumCognitiveSystem    │
  │  谁执行量子测量(Born)？    → HilbertConsciousnessSpace│
  │  谁维持意识态稳定？        → HilbertStabilityController│
  │  谁桥接量子→认知矩阵？     → HilbertRealtimeBridge    │
  │  谁提供量子计算基础单元？   → QuantumNeuron            │
  └─────────────────────────────────────────────────────┘

物理实现 100% 在 common/ 对应层，本目录为薄壳重导出。

内核填充记录：
  - 2026-07-15: 创建量子认知计算支撑薄壳（T1.0）
"""

# ── 量子认知系统（量子处理→认知→意识生成循环）──
from common.L4_1_models.quantum.cognitive.model import (
    QuantumCognitiveSystem,
    QuantumModule,
    CognitiveModule,
    ConsciousnessModule,
    QuantumMemorySystem,
    QuantumCognitiveAnalyzer,
)
from common.L4_1_models.quantum.cognitive._types import (
    QuantumState,
    QuantumCognitiveState,
    QuantumCognitiveCycle,
)

# ── 希尔伯特意识空间（量子态空间定义、态矢/密度矩阵、Born测量）──
from common.L4_1_models.hilbert.consciousness_space import (
    HilbertConsciousnessSpace,
    CognitiveHilbertBridge,
)
from common.L4_1_models.hilbert.extended import (
    ExtendedHilbertSpace,
    MultiChannelCognitiveBridge,
    HilbertTorchModule,
)

# ── 稳定性控制器（退相干控制、李雅普诺夫稳定性、意识稳态维持）──
from common.L3_0_base.base.hilbert.stability import (
    HilbertStabilityController,
    StabilityReport,
)

# ── 实时桥接（量子空间↔认知矩阵实时通道）──
from common.L4_0_engines.cognitive.integrations.bridges.hilbert.realtime import (
    HilbertRealtimeBridge,
)

# ── 量子神经元基础单元 ──
from common.L4_1_models.neural.quantum.neuron.simple import (
    SimpleQuantumNeuron,
    SimpleQuantumLayer,
)
from common.L4_1_models.neural.special.quantum_neuron import (
    QuantumNeuron,
    QuantumLayer,
)


import logging
_logger = logging.getLogger(__name__)
def get_quantum_engine(config: dict = None):
    """获取量子认知引擎实例（统一访问入口）

    Args:
        config: 配置字典，可包含：
            - quantum_qubits: 量子比特数（默认4）
            - latent_dim: 潜在维度（默认64）
            - unified_dim: 统一维度（默认128）
            - hilbert_dim: 希尔伯特空间维度（默认64）

    Returns:
        QuantumCognitiveSystem 实例
    """
    config = config or {}
    return QuantumCognitiveSystem(
        quantum_qubits=config.get("quantum_qubits", 4),
        latent_dim=config.get("latent_dim", 64),
        unified_dim=config.get("unified_dim", 128),
    )


def get_hilbert_space(dim: int = 64):
    """获取希尔伯特意识空间实例（全局统一：注册中心投影，L8 降级独立）

    Args:
        dim: 空间维度（默认64，与WB-CCM §7.2一致）

    Returns:
        HilbertConsciousnessSpace 兼容实例（ProjectedSpace 或独立空间）
    """
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        reg = ConsciousnessRegistry.get_instance()
        if reg is not None and reg.ok:
            return reg.create_projected_space("quantum_factory", dim, "register_only", None)
    except Exception as e:
        _logger.debug("get_hilbert_space 操作失败: %s", e)
    return HilbertConsciousnessSpace(dim=dim)


def get_stability_controller():
    """获取希尔伯特空间稳定性控制器实例

    Returns:
        HilbertStabilityController 实例
    """
    return HilbertStabilityController()


__all__ = [
    # 量子认知系统
    "QuantumCognitiveSystem",
    "QuantumModule",
    "CognitiveModule",
    "ConsciousnessModule",
    "QuantumMemorySystem",
    "QuantumCognitiveAnalyzer",
    # 量子状态类型
    "QuantumState",
    "QuantumCognitiveState",
    "QuantumCognitiveCycle",
    # 希尔伯特意识空间
    "HilbertConsciousnessSpace",
    "CognitiveHilbertBridge",
    "ExtendedHilbertSpace",
    "MultiChannelCognitiveBridge",
    "HilbertTorchModule",
    # 稳定性控制
    "HilbertStabilityController",
    "StabilityReport",
    # 实时桥接
    "HilbertRealtimeBridge",
    # 量子神经元
    "QuantumNeuron",
    "QuantumLayer",
    "SimpleQuantumNeuron",
    "SimpleQuantumLayer",
    # 统一访问入口
    "get_quantum_engine",
    "get_hilbert_space",
    "get_stability_controller",
]
