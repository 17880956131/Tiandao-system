# -*- coding: utf-8 -*-
"""意识门控模块 — 三线验证→门控→认知矩阵提交

金字塔结构:
  L3: BaseGatekeeper         — 抽象基类 (common.L3_0_base.base.consciousness.gatekeeper)
  L4: ConsciousnessGate      — 纯算法实现 (本目录 gate.py)
  L4: NeuralVerificationLine — 神经网络验证线 (neural_verification_line.py)
  L5: ConsciousnessGateOrchestrator — 编排服务 (L5_2_services/orchestrators/consciousness_gate/)

组件:
  - GateDecision / GateHistory: 数据类 (L3 base)
  - ConsciousnessGate: 纯算法门控 (L4 model)
  - NeuralVerificationLine: 神经网络第四验证线 (L4 model)
  - UnifiedNeuralFeatureEncoder: NN特征编码器 (L4 model)

用法:
  # L4 纯算法 (无副作用):
  from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate
  gate = ConsciousnessGate(base_threshold=0.50)
  decision = gate.evaluate(freq_data, kg_data, nc_data)

  # L5 编排 (带矩阵提交):
  from common.L5_2_services.orchestrators.consciousness_gate import ConsciousnessGateOrchestrator
  orch = ConsciousnessGateOrchestrator.from_config(config)
  orch.bind_matrix(matrix)
  decision = orch.gate_and_submit(...)
"""

from common.L4_1_models.cognitive.consciousness_gateway.gate import (
    ConsciousnessGate,
)
from common.L4_1_models.cognitive.consciousness_gateway.neural_verification_line import (
    NeuralVerificationLine,
    UnifiedNeuralFeatureEncoder,
)
from common.L3_0_base.base.consciousness.gatekeeper import (
    GateDecision,
    GateHistory,
    BaseGatekeeper,
)

# 兼容旧路径: 保留旧版本的 ConsciousnessGateway 别名
from common.L4_1_models.cognitive.consciousness_gateway.gateway import (
    ConsciousnessGateway,
    GatewayDecision,
    GatewayState,
    create_consciousness_gateway,
)

__all__ = [
    # L3 基类
    "BaseGatekeeper",
    "GateDecision",
    "GateHistory",
    # L4 纯算法
    "ConsciousnessGate",
    "NeuralVerificationLine",
    "UnifiedNeuralFeatureEncoder",
    # 兼容旧版本 (deprecated, 建议使用 ConsciousnessGate + L5 编排器)
    "ConsciousnessGateway",
    "GatewayDecision",
    "GatewayState",
    "create_consciousness_gateway",
]
