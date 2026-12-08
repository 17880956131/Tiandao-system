# -*- coding: utf-8 -*-
"""
脑液编排器 — 重导出真实实现

从 common.L4_1_models.snn.brain_fluid_orchestrator 重新导出。
存根原在 models/neural/，真实实现在 models/snn/。
"""

from common.L4_1_models.snn.brain.fluid.orchestrator import (
    BrainFluidOrchestrator,
    FrequencyToCurrentEncoder,
)
from common.L4_1_models.snn.brain.fluid.snn_modules import (
    SNNEncoder,
    SNNDecoder,
)

from types import SimpleNamespace


def get_brain_fluid_orchestrator(
    entity_dim: int = 128,
    time_steps: int = 50,
    tau: float = 15.0,
):
    """工厂函数 — _system_mount.yaml init_method 入口。"""
    orch = BrainFluidOrchestrator()
    return SimpleNamespace(
        orchestrator=orch,
        encoder=orch.encoder if hasattr(orch, "encoder") else None,
        decoder=orch.decoder if hasattr(orch, "decoder") else None,
    )


__all__ = [
    "BrainFluidOrchestrator",
    "FrequencyToCurrentEncoder",
    "SNNEncoder",
    "SNNDecoder",
    "get_brain_fluid_orchestrator",
]
