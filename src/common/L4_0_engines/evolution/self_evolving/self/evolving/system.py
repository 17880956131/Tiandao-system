# -*- coding: utf-8 -*-
"""
天道自演化架构 v16.0 — 三层动态化: 模型自组装 + 系统自组织 + 权重自演化

此文件为 re-export 壳。真实实现已拆分到:
  - self_evolving_types.py       (TrainingLogEntry / HardwareProfile / PipelineNode)
  - self_evolving_model.py       (SelfAssemblingModel)
  - self_evolving_pipeline.py    (TrainingLogReplay / WeightStackPipeline / SelfOrganizingSystem)
  - self_evolving_orchestrator.py (SelfEvolvingOrchestrator / main) [runtime 层]

对外接口保持兼容: `from common.L5_0_core.self_evolving_system import SelfEvolvingOrchestrator` 仍然有效。
"""

from common.L1_0_definitions.types.self.evolving.types import (
    TrainingLogEntry,
    HardwareProfile,
    PipelineNode,
)
from common.L4_0_engines.modeling import (
    SelfAssemblingModel,
)
from common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline import (
    TrainingLogReplay,
    WeightStackPipeline,
    SelfOrganizingSystem,
)
from common.L3_0_base.base.service.service_locator import get_service

_RUNTIME_SYMBOLS = {
    "SelfEvolvingOrchestrator",
    "main",
    "SEP",
}

__all__ = [
    "TrainingLogEntry",
    "HardwareProfile",
    "PipelineNode",
    "TrainingLogReplay",
    "WeightStackPipeline",
    "SelfAssemblingModel",
    "SelfOrganizingSystem"
]





def __getattr__(name):
    if name not in _RUNTIME_SYMBOLS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    _sev = get_service("self_evolving")
    if _sev and name in _sev:
        return _sev[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
