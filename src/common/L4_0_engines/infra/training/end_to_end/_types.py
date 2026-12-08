# -*- coding: utf-8 -*-
"""EndToEndTrainingPipeline 类型定义"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


from common.L1_0_definitions.types.simulation.engine_types import PipelineStage


@dataclass
class PipelineModule:
    module_id: str
    module: Any
    stage: PipelineStage
    trainable: bool = True
    lr_scale: float = 1.0
    loss_weight: float = 1.0
    version: str = "1.0.0"
    enabled: bool = True


@dataclass
class E2EResult:
    step: int
    total_loss: float
    stage_losses: Dict[str, float] = field(default_factory=dict)
    stage_gradients: Dict[str, float] = field(default_factory=dict)
    stage_outputs: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
