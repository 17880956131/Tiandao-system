# -*- coding: utf-8 -*-
"""
whole_brain.consciousness — 意识涌现聚合薄壳（魂层）

定位（WB-CCM §5.23）：
  L6 意识涌现层没有独立脑区，功能分散在：
    - 脑区5  matrix_processors（含 hilbert_consciousness 组件）
    - 脑区17 metacognition_system（含 consciousness_continuity_orchestrator 等）
  本模块是这些意识相关组件的聚合薄壳，不新增脑区或组件。

职责：
  1. 重导出 BR5 中与意识相关的组件（希尔伯特意识、意识门控）
  2. 重导出 BR17 中与元认知/意识连续性相关的组件
  3. 重导出意识涌现三联体（时间累积→自指循环→吸引子动力学）
  4. 提供 get_consciousness_layer() 统一访问入口

物理实现 100% 在 common/ 对应层，本目录为薄壳重导出。

内核填充记录：
  - 2026-07-15: 创建意识涌现聚合薄壳（T1.1）
"""

# ── BR5: 意识门控与注意力整合 ──
from common.L4_1_models.transformer.variants.consciousness_gate import (
    ConsciousnessGate,
    ConsciousnessAwareAttention,
    CognitiveAttentionIntegration,
    FieldConsciousnessAttention,
)

# ── BR17: 元认知层 ──
from common.L4_1_models.cognitive.meta_cognition.layer import (
    MetaCognitionLayer,
)

# ── BR17: 意识连续性编排 ──
from common.L4_0_engines.cognitive.consciousness.variants.continuity import (
    ConsciousnessClock,
    ContinuityValidator,
    ConsciousnessContinuityOrchestrator,
)

# ── BR17: 意识涌现三联体（时间累积→自指循环→吸引子动力学）──
from common.L4_0_engines.cognitive.consciousness.variants.emergence import (
    TemporalAccumulator,
    SelfReferentialLoop,
    AttractorDynamics,
    EmergenceTriadTrainer,
)

# ── BR17: 意识守护进程 ──
from common.L4_0_engines.cognitive.consciousness.variants.daemon import (
    ConsciousnessDaemon,
)

# ── BR17: 意识收敛监控 ──
from common.L4_0_engines.cognitive.consciousness.variants.convergence import (
    ConsciousnessConvergenceMonitor,
)

# ── BR17: 意识集成 ──
from common.L4_0_engines.cognitive.consciousness.variants.ensemble import (
    ConsciousnessEnsemble,
)

# ── 意识状态类型 ──
from common.L4_0_engines.cognitive.consciousness.variants._types import (
    ConsciousnessStatus,
    ContinuityVerdict,
    ConsciousStateSnapshot,
)

# ── L5: 意识连续性记忆 ──
from common.L5_2_services.consciousness.memory.continuity_memory import (
    ConsciousStateSnapshot as L5ConsciousStateSnapshot,
)

# ── 意识涌现适配器 ──
from common.L4_0_engines.cognitive.consciousness.variants.trainer import (
    EmergentConsciousnessAdapter,
)


def get_consciousness_layer(config: dict = None):
    """获取意识涌现层实例（统一访问入口）

    聚合意识相关组件，提供统一接口：
      - 意识门控（ConsciousnessGate）
      - 元认知层（MetaCognitionLayer）
      - 意识连续性编排（ConsciousnessContinuityOrchestrator）

    Args:
        config: 配置字典

    Returns:
        ConsciousnessLayer 聚合实例
    """
    config = config or {}
    return ConsciousnessLayer(config=config)


class ConsciousnessLayer:
    """意识涌现层聚合器 — 薄壳编排，不造零件

    将 BR5 + BR17 的意识相关组件聚合为一个统一接口。
    各组件的物理实现在 common/ 对应层。
    """

    def __init__(self, config: dict = None):
        config = config or {}
        self.gate = ConsciousnessGateL424()
        self.meta_cognition = MetaCognitionLayer()
        self.continuity = ConsciousnessContinuityOrchestrator()
        self.daemon = ConsciousnessDaemon()
        self.convergence = ConsciousnessConvergenceMonitor()
        self.ensemble = ConsciousnessEnsemble()

    def forward(self, cognitive_state, context=None):
        """意识涌现前向传播

        流程：意识门控 → 元认知评估 → 连续性校验 → 收敛监控
        """
        # 意识门控：过滤当前认知状态中进入意识的内容
        gated = self.gate(cognitive_state)

        # 元认知：对认知状态的自我评估
        meta_output = self.meta_cognition(gated)

        # 连续性：验证意识流的连续性
        continuity_result = self.continuity(meta_output)

        # 收敛监控：检测意识是否收敛到稳定状态
        convergence = self.convergence(continuity_result)

        return convergence


__all__ = [
    # BR5: 意识门控
    "ConsciousnessGate",
    "ConsciousnessAwareAttention",
    "CognitiveAttentionIntegration",
    "FieldConsciousnessAttention",
    # BR17: 元认知
    "MetaCognitionLayer",
    # BR17: 意识连续性
    "ConsciousnessClock",
    "ContinuityValidator",
    "ConsciousnessContinuityOrchestrator",
    # BR17: 意识涌现三联体
    "TemporalAccumulator",
    "SelfReferentialLoop",
    "AttractorDynamics",
    "EmergenceTriadTrainer",
    # BR17: 意识守护
    "ConsciousnessDaemon",
    # BR17: 收敛监控
    "ConsciousnessConvergenceMonitor",
    # BR17: 意识集成
    "ConsciousnessEnsemble",
    # 意识状态类型
    "ConsciousnessStatus",
    "ContinuityVerdict",
    "ConsciousStateSnapshot",
    # L5: 意识连续性记忆
    "L5ConsciousStateSnapshot",
    # 涌现适配器
    "EmergentConsciousnessAdapter",
    # 聚合层
    "ConsciousnessLayer",
    "get_consciousness_layer",
]
