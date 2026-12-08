# -*- coding: utf-8 -*-
"""意识门控编排服务 — L5 服务层

ConsciousnessGateOrchestrator:
  L5 编排层, 封装:
    - 绑定 L4 纯算法 ConsciousnessGate
    - 绑定 CognitiveMatrixCore
    - gate_and_submit(): 门控 → 矩阵提交
    - from_config(): 配置驱动构建
"""

from common.L5_2_services.orchestrators.consciousness_gate.orchestrator import (
    ConsciousnessGateOrchestrator,
)

__all__ = [
    "ConsciousnessGateOrchestrator",
]
